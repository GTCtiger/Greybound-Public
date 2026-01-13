#pragma once
#include "Common.h"

class ThreadPool {
public:
    explicit ThreadPool(uint32_t threads = std::max(1u, std::thread::hardware_concurrency()-5u)) {
        stop.store(false, std::memory_order_relaxed);
        workers.reserve(threads);
        for (uint32_t i = 0; i < threads; ++i) {
            workers.emplace_back([this]() {
                for (;;) {
                    std::function<void()> job;
                    {
                        std::unique_lock<std::mutex> lock(m);
                        cv.wait(lock, [&] { return stop.load(std::memory_order_relaxed) || !q.empty(); });
                        if (stop.load(std::memory_order_relaxed) && q.empty()) return;
                        job = std::move(q.front());
                        q.pop();
                    }
                    job();
                }
            });
        }
    }
    ~ThreadPool() {
        stop.store(true, std::memory_order_relaxed);
        cv.notify_all();
        for (auto& t : workers) if (t.joinable()) t.join();
    }
    template <class F>
    auto enqueue(F&& f) -> std::future<decltype(f())> {
        using R = decltype(f());
        auto task = std::make_shared<std::packaged_task<R()>>(std::forward<F>(f));
        std::future<R> fut = task->get_future();
        {
            std::lock_guard<std::mutex> lock(m);
            q.emplace([task]() { (*task)(); });
        }
        cv.notify_one();
        return fut;
    }
private:
    std::vector<std::thread> workers;
    std::queue<std::function<void()>> q;
    std::mutex m;
    std::condition_variable cv;
    std::atomic<bool> stop{ false };
};
