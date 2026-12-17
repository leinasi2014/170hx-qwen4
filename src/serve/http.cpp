#include "serve/http.h"

#include "core/host/log.h"
#include "serve/web_ui.h"

#include <httplib.h>

#if !defined(_WIN32)
#include <netinet/tcp.h>
#include <sys/socket.h>
#endif

#include <algorithm>
#include <cstddef>
#include <exception>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

namespace seppia::serve {
namespace {

#if defined(_WIN32)
template <class T>
void set_sockopt(socket_t sock, int level, int opt, const T& val) noexcept {
    (void)::setsockopt(sock, level, opt, reinterpret_cast<const char*>(&val),
                       static_cast<int>(sizeof(val)));
}
#else
template <class T>
void set_sockopt(socket_t sock, int level, int opt, const T& val) noexcept {
    (void)::setsockopt(sock, level, opt, &val, static_cast<socklen_t>(sizeof(val)));
}
#endif

#if defined(__linux__)
constexpr int k_keepalive_idle_s = 10;
constexpr int k_keepalive_interval_s = 3;
constexpr int k_keepalive_probes = 3;
constexpr unsigned int k_tcp_user_timeout_ms = 15000;
#endif

void configure_socket(socket_t sock) noexcept {
    httplib::default_socket_options(sock);
    const int enabled = 1;
    set_sockopt(sock, IPPROTO_TCP, TCP_NODELAY, enabled);
#if defined(__linux__)
    set_sockopt(sock, SOL_SOCKET, SO_KEEPALIVE, enabled);
    set_sockopt(sock, IPPROTO_TCP, TCP_KEEPIDLE, k_keepalive_idle_s);
    set_sockopt(sock, IPPROTO_TCP, TCP_KEEPINTVL, k_keepalive_interval_s);
    set_sockopt(sock, IPPROTO_TCP, TCP_KEEPCNT, k_keepalive_probes);
    set_sockopt(sock, IPPROTO_TCP, TCP_USER_TIMEOUT, k_tcp_user_timeout_ms);
#endif
}

std::string route_path(const httplib::Request& req) {
    std::string path = req.target.substr(0, req.target.find('?'));
    while (path.size() > 1 && path.back() == '/') path.pop_back();
    return path;
}

void send_json(httplib::Response& res, int status, const Json& body) {
    res.status = status;
    res.set_content(dump(body), "application/json");
}

std::optional<std::string_view> extract_response_id(std::string_view path) noexcept {
    for (const std::string_view prefix : {"/v1/responses/", "/responses/"}) {
        if (path.starts_with(prefix) && path.size() > prefix.size()) {
            const std::string_view id = path.substr(prefix.size());
            if (id.find('/') == std::string_view::npos) return id;
        }
    }
    return std::nullopt;
}

}

struct Server::Impl {
    Impl(Engine& engine, const text::ChatFormat& fmt, ServerOptions options)
        : chat(engine, fmt, std::move(options)) {
        const SchedulerStats st = chat.scheduler().stats();
        const int eff_max_batch = std::max(1, std::max(engine.max_batch(), st.max_batch));
        const int eff_max_queue = std::max(0, st.max_queue);
        const std::size_t pool_threads =
            static_cast<std::size_t>(std::max(16, eff_max_batch + eff_max_queue + 4));
        const std::size_t max_queued_requests =
            std::max<std::size_t>(1024, pool_threads * 4);
        http.new_task_queue = [pool_threads, max_queued_requests] {
            return new httplib::ThreadPool(pool_threads, max_queued_requests);
        };
        http.set_socket_options(configure_socket);
        http.set_exception_handler([](const httplib::Request&, httplib::Response& res,
                                      std::exception_ptr ep) {
            std::string msg = "internal server error";
            try {
                if (ep) std::rethrow_exception(ep);
            } catch (const std::exception& e) {
                msg = std::string("internal error: ") + e.what();
            } catch (...) {
            }
            log::error(msg);
            send_json(res, 500, error_body(500, msg));
        });
        register_routes();
    }

    ~Impl() { stop(); }

    void register_routes() {
        http.Get(R"(.*)", [this](const httplib::Request& req, httplib::Response& res) { handle_get(req, res); });
        http.Post(R"(.*)", [this](const httplib::Request& req, httplib::Response& res) { handle_post(req, res); });
        http.Delete(R"(.*)", [this](const httplib::Request& req, httplib::Response& res) { handle_delete(req, res); });
    }

    void handle_get(const httplib::Request& req, httplib::Response& res) {
        const std::string path = route_path(req);
        if (path == "/" || path == "/index.html") {
            res.status = 200;
            res.set_header("Cache-Control", "no-cache");
            res.set_content(k_web_ui_html.data(), k_web_ui_html.size(), "text/html; charset=utf-8");
        } else if (path == "/health") {
            send_json(res, 200, chat.health_json());
        } else if (path == "/v1/models") {
            send_json(res, 200, Json{{"object", "list"}, {"data", Json::array({chat.model_card()})}});
        } else if (path == "/v1/models/" + chat.model_id()) {
            send_json(res, 200, chat.model_card());
        } else if (path == "/v1/stats") {
            send_json(res, 200, chat.live_stats_json());
        } else if (path == "/v1/logs") {
            Json arr = Json::array();
            for (const log::Entry& e : log::recent(200)) {
                arr.push_back(Json{
                    {"seq", e.seq},
                    {"time", e.time},
                    {"level", e.level},
                    {"msg", e.message},
                });
            }
            send_json(res, 200, Json{{"logs", std::move(arr)}});
        } else if (const auto id = extract_response_id(path)) {
            chat.handle_responses_get(req, res, *id);
        } else {
            send_json(res, 404, error_body(404, "no route for GET " + path));
        }
    }

    void handle_post(const httplib::Request& req, httplib::Response& res) {
        const std::string path = route_path(req);
        if (path == "/v1/chat/completions") {
            chat.handle_completions(req, res);
        } else if (path == "/v1/messages" || path == "/messages") {
            chat.handle_anthropic_messages(req, res);
        } else if (path == "/v1/messages/count_tokens" || path == "/messages/count_tokens") {
            chat.handle_anthropic_count_tokens(req, res);
        } else if (path == "/v1/responses" || path == "/responses") {
            chat.handle_responses_create(req, res);
        } else if (path == "/v1/responses/input_tokens" || path == "/responses/input_tokens") {
            chat.handle_responses_input_tokens(req, res);
        } else {
            send_json(res, 404, error_body(404, "no route for POST " + path));
        }
    }

    void handle_delete(const httplib::Request& req, httplib::Response& res) {
        const std::string path = route_path(req);
        if (const auto id = extract_response_id(path)) {
            chat.handle_responses_delete(req, res, *id);
        } else {
            send_json(res, 404, error_body(404, "no route for DELETE " + path));
        }
    }

    void stop() {
        chat.close();
        http.stop();
        if (thread.joinable()) thread.join();
    }

    ChatService chat;
    httplib::Server http;
    int port = 0;
    std::thread thread;
};

Server::Server(Engine& engine, const text::ChatFormat& fmt, ServerOptions options)
    : impl_(std::make_unique<Impl>(engine, fmt, std::move(options))) {}

Server::~Server() = default;

bool Server::bind(const std::string& host, int port) {
    if (port == 0) {
        impl_->port = impl_->http.bind_to_any_port(host);
        return impl_->port > 0;
    }
    impl_->port = port;
    return impl_->http.bind_to_port(host, port);
}

int Server::port() const noexcept { return impl_->port; }

bool Server::listen() { return impl_->http.listen_after_bind(); }

void Server::start() {
    impl_->thread = std::thread([this] { impl_->http.listen_after_bind(); });
    impl_->http.wait_until_ready();
}

void Server::stop() { impl_->stop(); }

const std::string& Server::model_id() const noexcept { return impl_->chat.model_id(); }

int Server::max_model_len() const noexcept { return impl_->chat.max_model_len(); }

Scheduler& Server::scheduler() noexcept { return impl_->chat.scheduler(); }

}
