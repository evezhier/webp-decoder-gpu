#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include <webp/decode.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace py = pybind11;

namespace {

class ThreadPool {
 public:
  explicit ThreadPool(size_t num_threads) {
    workers_.reserve(num_threads);
    for (size_t index = 0; index < num_threads; ++index) {
      workers_.emplace_back([this]() {
        while (true) {
          std::function<void()> task;
          {
            std::unique_lock<std::mutex> lock(mutex_);
            condition_.wait(lock, [this]() {
              return stopping_ || !tasks_.empty();
            });
            if (stopping_ && tasks_.empty()) {
              return;
            }
            task = std::move(tasks_.front());
            tasks_.pop_front();
          }
          task();
        }
      });
    }
  }

  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  ~ThreadPool() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stopping_ = true;
    }
    condition_.notify_all();
    for (std::thread& worker : workers_) {
      worker.join();
    }
  }

  void enqueue(std::function<void()> task) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (stopping_) {
        throw std::runtime_error("enqueue on stopped ThreadPool");
      }
      tasks_.push_back(std::move(task));
    }
    condition_.notify_one();
  }

 private:
  std::vector<std::thread> workers_;
  std::deque<std::function<void()>> tasks_;
  std::mutex mutex_;
  std::condition_variable condition_;
  bool stopping_ = false;
};

ThreadPool& get_pool(int num_threads) {
  static std::unique_ptr<ThreadPool> pool;
  static size_t pool_size = 0;
  static std::mutex pool_mutex;

  const size_t requested = static_cast<size_t>(std::max(1, num_threads));
  std::lock_guard<std::mutex> lock(pool_mutex);
  if (!pool || requested > pool_size) {
    pool = std::make_unique<ThreadPool>(requested);
    pool_size = requested;
  }
  return *pool;
}

struct DecodeTask {
  const uint8_t* input = nullptr;
  size_t input_size = 0;
  uint8_t* output = nullptr;
  int height = 0;
  int width = 0;
  bool success = false;
};

void decode_rgb(DecodeTask& task) {
  int actual_width = 0;
  int actual_height = 0;
  if (!WebPGetInfo(
          task.input,
          task.input_size,
          &actual_width,
          &actual_height) ||
      actual_width != task.width ||
      actual_height != task.height) {
    return;
  }

  task.success = WebPDecodeRGBInto(
      task.input,
      task.input_size,
      task.output,
      static_cast<size_t>(task.height) * task.width * 3,
      task.width * 3) != nullptr;
}

torch::Tensor decode_rgb_batch_parallel(
    py::list webps,
    int height,
    int width,
    int num_threads) {
  if (height <= 0 || width <= 0) {
    throw py::value_error("height and width must be positive");
  }
  if (num_threads <= 0) {
    throw py::value_error("num_threads must be positive");
  }

  const size_t batch_size = webps.size();
  torch::Tensor output = torch::empty(
      {
          static_cast<int64_t>(batch_size),
          static_cast<int64_t>(height),
          static_cast<int64_t>(width),
          3,
      },
      torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCPU));
  if (batch_size == 0) {
    return output;
  }

  const size_t frame_size = static_cast<size_t>(height) * width * 3;
  uint8_t* output_data = output.data_ptr<uint8_t>();
  std::vector<DecodeTask> tasks(batch_size);

  for (size_t index = 0; index < batch_size; ++index) {
    py::handle webp = webps[index];
    if (!PyBytes_Check(webp.ptr())) {
      throw py::type_error("webps entries must be bytes");
    }
    char* input = nullptr;
    Py_ssize_t input_size = 0;
    if (PyBytes_AsStringAndSize(webp.ptr(), &input, &input_size) != 0) {
      throw py::error_already_set();
    }

    DecodeTask& task = tasks[index];
    task.input = reinterpret_cast<const uint8_t*>(input);
    task.input_size = static_cast<size_t>(input_size);
    task.output = output_data + index * frame_size;
    task.height = height;
    task.width = width;
  }

  {
    py::gil_scoped_release release;
    ThreadPool& pool = get_pool(num_threads);
    std::atomic<size_t> remaining{batch_size};
    std::mutex wait_mutex;
    std::condition_variable wait_condition;

    for (size_t index = 0; index < batch_size; ++index) {
      pool.enqueue([&, index]() {
        decode_rgb(tasks[index]);
        if (remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
          std::lock_guard<std::mutex> lock(wait_mutex);
          wait_condition.notify_one();
        }
      });
    }

    std::unique_lock<std::mutex> lock(wait_mutex);
    wait_condition.wait(lock, [&remaining]() {
      return remaining.load(std::memory_order_acquire) == 0;
    });
  }

  for (size_t index = 0; index < batch_size; ++index) {
    if (!tasks[index].success) {
      throw std::runtime_error(
          "libwebp failed to decode frame " + std::to_string(index) +
          " at the requested dimensions");
    }
  }
  return output;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.doc() =
      "Direct libwebp RGB batch decoder for accuracy and performance reference";
  module.def(
      "decode_rgb_batch_parallel",
      &decode_rgb_batch_parallel,
      py::arg("webps"),
      py::arg("height"),
      py::arg("width"),
      py::arg("num_threads") = 8);
}
