#include "stanc_process.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <spawn.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
extern char** environ;
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
#endif

namespace stanli::tooling {
namespace {

struct ProcessResult {
  std::string out;
  std::string err;
  int status = 0;
};

#ifdef _WIN32

class Handle {
 public:
  explicit Handle(HANDLE handle = INVALID_HANDLE_VALUE) : handle_(handle) {}
  Handle(const Handle&) = delete;
  Handle& operator=(const Handle&) = delete;
  Handle(Handle&& other) noexcept : handle_(other.release()) {}
  Handle& operator=(Handle&& other) noexcept {
    reset(other.release());
    return *this;
  }
  ~Handle() { reset(); }

  HANDLE get() const { return handle_; }
  HANDLE release() {
    const HANDLE handle = handle_;
    handle_ = INVALID_HANDLE_VALUE;
    return handle;
  }
  void reset(HANDLE handle = INVALID_HANDLE_VALUE) {
    if (handle_ != INVALID_HANDLE_VALUE && handle_ != nullptr)
      CloseHandle(handle_);
    handle_ = handle;
  }

 private:
  HANDLE handle_;
};

std::runtime_error windows_error(const char* operation) {
  return std::runtime_error(std::string(operation) + " failed (Windows error " +
                            std::to_string(GetLastError()) + ")");
}

std::wstring widen_utf8(const std::string& text) {
  if (text.empty()) return {};
  const int size =
      MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, text.data(),
                          static_cast<int>(text.size()), nullptr, 0);
  if (size == 0) throw windows_error("MultiByteToWideChar");
  std::wstring wide(static_cast<size_t>(size), L'\0');
  if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, text.data(),
                          static_cast<int>(text.size()), wide.data(),
                          size) == 0)
    throw windows_error("MultiByteToWideChar");
  return wide;
}

// CreateProcess receives one command-line string even when the application is
// named separately. Quote each argv element by the CommandLineToArgvW rules so
// spaces and trailing backslashes survive unchanged in the child.
std::wstring quote_windows_arg(const std::wstring& arg) {
  if (arg.find_first_of(L" \t\n\v\"") == std::wstring::npos) return arg;
  std::wstring quoted(1, L'"');
  size_t backslashes = 0;
  for (const wchar_t ch : arg) {
    if (ch == L'\\') {
      ++backslashes;
      continue;
    }
    if (ch == L'"') {
      quoted.append(backslashes * 2 + 1, L'\\');
      quoted.push_back(ch);
    } else {
      quoted.append(backslashes, L'\\');
      quoted.push_back(ch);
    }
    backslashes = 0;
  }
  quoted.append(backslashes * 2, L'\\');
  quoted.push_back(L'"');
  return quoted;
}

std::string read_pipe_windows(HANDLE pipe) {
  std::string out;
  std::array<char, 1 << 16> buffer;
  for (;;) {
    DWORD read_size = 0;
    if (!ReadFile(pipe, buffer.data(), static_cast<DWORD>(buffer.size()),
                  &read_size, nullptr)) {
      if (GetLastError() == ERROR_BROKEN_PIPE) break;
      throw windows_error("ReadFile");
    }
    if (read_size == 0) break;
    out.append(buffer.data(), read_size);
  }
  // _popen(..., "r") used to give callers a text-mode stream. Preserve that
  // behavior now that ReadFile sees the child's raw CRLF bytes.
  std::string normalized;
  normalized.reserve(out.size());
  for (size_t i = 0; i < out.size(); ++i) {
    if (out[i] == '\r' && i + 1 < out.size() && out[i + 1] == '\n') continue;
    normalized.push_back(out[i]);
  }
  return normalized;
}

ProcessResult run_process_windows(const std::string& exe,
                                  const std::vector<std::string>& args) {
  SECURITY_ATTRIBUTES inheritable{};
  inheritable.nLength = sizeof(inheritable);
  inheritable.bInheritHandle = TRUE;

  HANDLE raw_read = INVALID_HANDLE_VALUE;
  HANDLE raw_write = INVALID_HANDLE_VALUE;
  if (!CreatePipe(&raw_read, &raw_write, &inheritable, 0))
    throw windows_error("CreatePipe");
  Handle read_pipe(raw_read);
  Handle write_pipe(raw_write);
  if (!SetHandleInformation(read_pipe.get(), HANDLE_FLAG_INHERIT, 0))
    throw windows_error("SetHandleInformation");
  HANDLE raw_err_read = INVALID_HANDLE_VALUE;
  HANDLE raw_err_write = INVALID_HANDLE_VALUE;
  if (!CreatePipe(&raw_err_read, &raw_err_write, &inheritable, 0))
    throw windows_error("CreatePipe");
  Handle err_read_pipe(raw_err_read);
  Handle err_write_pipe(raw_err_write);
  if (!SetHandleInformation(err_read_pipe.get(), HANDLE_FLAG_INHERIT, 0))
    throw windows_error("SetHandleInformation");

  Handle null_device(CreateFileW(
      L"NUL", GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
      &inheritable, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr));
  if (null_device.get() == INVALID_HANDLE_VALUE)
    throw windows_error("CreateFileW(NUL)");

  const std::wstring executable = widen_utf8(exe);
  std::wstring command_line = quote_windows_arg(executable);
  for (const auto& arg : args) {
    command_line.push_back(L' ');
    command_line += quote_windows_arg(widen_utf8(arg));
  }

  STARTUPINFOW startup{};
  startup.cb = sizeof(startup);
  startup.dwFlags = STARTF_USESTDHANDLES;
  startup.hStdInput = null_device.get();
  startup.hStdOutput = write_pipe.get();
  startup.hStdError = err_write_pipe.get();
  PROCESS_INFORMATION process{};
  if (!CreateProcessW(executable.c_str(), command_line.data(), nullptr, nullptr,
                      TRUE, CREATE_NO_WINDOW, nullptr, nullptr, &startup,
                      &process))
    throw windows_error("CreateProcessW");
  Handle process_handle(process.hProcess);
  Handle thread_handle(process.hThread);
  write_pipe.reset();
  err_write_pipe.reset();
  null_device.reset();

  ProcessResult result;
  std::string error_text;
  std::thread error_reader([&] {
    try {
      error_text = read_pipe_windows(err_read_pipe.get());
    } catch (const std::exception&) {
    }
  });
  try {
    result.out = read_pipe_windows(read_pipe.get());
  } catch (...) {
    error_reader.join();
    throw;
  }
  error_reader.join();
  result.err = std::move(error_text);
  if (WaitForSingleObject(process_handle.get(), INFINITE) != WAIT_OBJECT_0)
    throw windows_error("WaitForSingleObject");
  DWORD exit_code = 0;
  if (!GetExitCodeProcess(process_handle.get(), &exit_code))
    throw windows_error("GetExitCodeProcess");
  result.status = static_cast<int>(exit_code);
  return result;
}

#else

// Reads until EOF; on error returns false and leaves errno set.
bool read_fd(int fd, std::string& out) {
  std::array<char, 1 << 16> buffer;
  for (;;) {
    const ssize_t read_size = read(fd, buffer.data(), buffer.size());
    if (read_size > 0) {
      out.append(buffer.data(), static_cast<size_t>(read_size));
      continue;
    }
    if (read_size == -1 && errno == EINTR) continue;
    return read_size == 0;
  }
}

struct ScopedFd {
  int fd = -1;
  ScopedFd() = default;
  explicit ScopedFd(int value) : fd(value) {}
  ScopedFd(const ScopedFd&) = delete;
  ScopedFd& operator=(const ScopedFd&) = delete;
  ~ScopedFd() { reset(); }
  void reset(int value = -1) {
    if (fd >= 0) close(fd);
    fd = value;
  }
};

void make_cloexec_pipe(ScopedFd& read_end, ScopedFd& write_end) {
  int fds[2] = {-1, -1};
#if defined(__linux__)
  if (pipe2(fds, O_CLOEXEC) != 0)
    throw std::runtime_error(std::string("pipe2 failed: ") +
                             std::strerror(errno));
  read_end.reset(fds[0]);
  write_end.reset(fds[1]);
#else
  if (pipe(fds) != 0)
    throw std::runtime_error(std::string("pipe failed: ") +
                             std::strerror(errno));
  read_end.reset(fds[0]);
  write_end.reset(fds[1]);
  for (int fd : {read_end.fd, write_end.fd}) {
    if (fcntl(fd, F_SETFD, FD_CLOEXEC) == -1)
      throw std::runtime_error(std::string("fcntl(F_SETFD) failed: ") +
                               std::strerror(errno));
  }
#endif
}

// Keep pipe descriptors strictly above STDERR_FILENO so adddup2/addclose in
// posix_spawn can never collide with or close stdin/stdout/stderr even when a
// caller closed fds 0..2.
void move_above_stdio(ScopedFd& slot) {
  if (slot.fd > STDERR_FILENO) return;
  const int moved = fcntl(slot.fd, F_DUPFD_CLOEXEC, STDERR_FILENO + 1);
  if (moved == -1)
    throw std::runtime_error(std::string("fcntl(F_DUPFD_CLOEXEC) failed: ") +
                             std::strerror(errno));
  slot.reset(moved);
}

ProcessResult run_process_posix(const std::string& exe,
                                const std::vector<std::string>& args) {
  std::vector<char*> argv;
  argv.push_back(const_cast<char*>(exe.c_str()));
  for (const auto& arg : args) argv.push_back(const_cast<char*>(arg.c_str()));
  argv.push_back(nullptr);

  ScopedFd out_read;
  ScopedFd out_write;
  ScopedFd err_read;
  ScopedFd err_write;
  pid_t child = 0;
  int spawn_err = 0;

  // Serialize pipe creation, CLOEXEC marking, and posix_spawn so concurrent
  // spawns on platforms without pipe2() cannot inherit a transiently
  // non-CLOEXEC pipe descriptor.
  {
    static std::mutex spawn_mu;
    std::lock_guard<std::mutex> lock(spawn_mu);

    make_cloexec_pipe(out_read, out_write);
    make_cloexec_pipe(err_read, err_write);
    move_above_stdio(out_read);
    move_above_stdio(out_write);
    move_above_stdio(err_read);
    move_above_stdio(err_write);

    posix_spawn_file_actions_t actions;
    if (const int err = posix_spawn_file_actions_init(&actions); err != 0)
      throw std::runtime_error(
          std::string("posix_spawn_file_actions_init failed: ") +
          std::strerror(err));
    struct ActionsGuard {
      posix_spawn_file_actions_t* actions;
      ~ActionsGuard() { posix_spawn_file_actions_destroy(actions); }
    } actions_guard{&actions};

    auto add_action = [&](int rc) {
      if (rc != 0)
        throw std::runtime_error(
            std::string("posix_spawn_file_actions failed: ") +
            std::strerror(rc));
    };
    // posix_spawn_file_actions_adddup2 clears FD_CLOEXEC on STDOUT/STDERR in
    // the child while avoiding fork() (unsafe with JIT W^X / ASan / threads).
    add_action(posix_spawn_file_actions_adddup2(&actions, out_write.fd,
                                                STDOUT_FILENO));
    add_action(posix_spawn_file_actions_adddup2(&actions, err_write.fd,
                                                STDERR_FILENO));
    add_action(posix_spawn_file_actions_addclose(&actions, out_read.fd));
    add_action(posix_spawn_file_actions_addclose(&actions, out_write.fd));
    add_action(posix_spawn_file_actions_addclose(&actions, err_read.fd));
    add_action(posix_spawn_file_actions_addclose(&actions, err_write.fd));

    spawn_err = posix_spawn(&child, exe.c_str(), &actions, nullptr, argv.data(),
                            environ);
  }

  if (spawn_err != 0) {
    if (spawn_err == ENOENT || spawn_err == EACCES || spawn_err == ENOTDIR ||
        spawn_err == ENOEXEC) {
      ProcessResult failed;
      failed.status = 127;
      return failed;
    }
    throw std::runtime_error(std::string("posix_spawn failed: ") +
                             std::strerror(spawn_err));
  }

  out_write.reset();
  err_write.reset();
  // The compiler can fill either pipe, so stderr drains on its own thread.
  ProcessResult result;
  std::string error_text;
  std::thread error_reader([&] { read_fd(err_read.fd, error_text); });
  const bool read_ok = read_fd(out_read.fd, result.out);
  const int read_error = errno;
  out_read.reset();
  error_reader.join();
  err_read.reset();
  result.err = std::move(error_text);
  int status = 0;
  while (waitpid(child, &status, 0) == -1) {
    if (errno != EINTR)
      throw std::runtime_error(std::string("waitpid failed: ") +
                               std::strerror(errno));
  }
  if (!read_ok)
    throw std::runtime_error(std::string("read failed: ") +
                             std::strerror(read_error));
  result.status = WIFEXITED(status) ? WEXITSTATUS(status) : 128;
  return result;
}

#endif

// A failing compiler's stderr is its error message, thrown as CompileError.
// A succeeding one's is returned in `stderr_text` without its final newline.
std::string run_compiler(const std::string& exe,
                         const std::vector<std::string>& args,
                         std::string& stderr_text) {
#ifdef _WIN32
  ProcessResult result = run_process_windows(exe, args);
#else
  ProcessResult result = run_process_posix(exe, args);
#endif
  std::string message = std::move(result.err);
  while (!message.empty() && (message.back() == '\n' || message.back() == '\r'))
    message.pop_back();
  if (result.status != 0)
    throw CompileError(message.empty() ? exe + " failed with exit status " +
                                             std::to_string(result.status)
                                       : message);
  stderr_text = std::move(message);
  return result.out;
}

// Minimal strict JSON reader extracting top-level `"warnings": [string, ...]`
// from stanli-compile's --messages-json file without pulling RapidJSON into
// stanli_stanc_process (which links standalone in test_stanc_process).
class WarningsJsonReader {
 public:
  explicit WarningsJsonReader(std::string_view input) : s_(input) {}

  std::vector<std::string> parse() {
    skip_ws();
    expect('{');
    skip_ws();
    bool found = false;
    std::vector<std::string> warnings;
    if (peek() != '}') {
      for (;;) {
        const std::string key = parse_string();
        skip_ws();
        expect(':');
        skip_ws();
        if (key == "warnings") {
          warnings = parse_string_array();
          found = true;
        } else {
          skip_value(0);
        }
        skip_ws();
        if (peek() == '}') break;
        expect(',');
        skip_ws();
      }
    }
    expect('}');
    skip_ws();
    if (pos_ != s_.size()) fail("trailing JSON content");
    if (!found) fail("messages JSON missing \"warnings\"");
    return warnings;
  }

 private:
  static constexpr int kMaxDepth = 64;

  [[noreturn]] [[gnu::noinline]] static void fail(const char* msg) {
    throw std::runtime_error(msg);
  }

  char peek() const {
    if (pos_ >= s_.size()) fail("unexpected end of JSON");
    return s_[pos_];
  }

  void expect(char ch) {
    if (peek() != ch)
      throw std::runtime_error(std::string("expected '") + ch + "' in JSON");
    ++pos_;
  }

  void skip_ws() {
    while (pos_ < s_.size()) {
      const char c = s_[pos_];
      if (c == ' ' || c == '\t' || c == '\r' || c == '\n')
        ++pos_;
      else
        break;
    }
  }

  void expect_literal(std::string_view lit) {
    if (s_.substr(pos_, lit.size()) != lit) fail("invalid JSON literal");
    pos_ += lit.size();
  }

  uint32_t parse_hex4() {
    if (pos_ + 4 > s_.size()) fail("truncated \\u escape in JSON");
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
      const char c = s_[pos_++];
      v <<= 4;
      if (c >= '0' && c <= '9')
        v |= static_cast<uint32_t>(c - '0');
      else if (c >= 'a' && c <= 'f')
        v |= static_cast<uint32_t>(c - 'a' + 10);
      else if (c >= 'A' && c <= 'F')
        v |= static_cast<uint32_t>(c - 'A' + 10);
      else
        fail("invalid hex digit in JSON \\u escape");
    }
    return v;
  }

  static void append_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7Fu) {
      out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
      out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
      out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
      out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
      out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
      out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
      out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
      out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
      out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
      out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
  }

  std::string parse_string() {
    expect('"');
    std::string out;
    for (;;) {
      const char ch = peek();
      ++pos_;
      if (ch == '"') return out;
      if (static_cast<unsigned char>(ch) < 0x20u)
        fail("unescaped control character in JSON string");
      if (ch != '\\') {
        out.push_back(ch);
        continue;
      }
      const char esc = peek();
      ++pos_;
      switch (esc) {
        case '"':
        case '\\':
        case '/':
          out.push_back(esc);
          break;
        case 'b':
          out.push_back('\b');
          break;
        case 'f':
          out.push_back('\f');
          break;
        case 'n':
          out.push_back('\n');
          break;
        case 'r':
          out.push_back('\r');
          break;
        case 't':
          out.push_back('\t');
          break;
        case 'u': {
          uint32_t cp = parse_hex4();
          if (cp >= 0xD800u && cp <= 0xDBFFu) {
            if (pos_ + 2 > s_.size() || s_[pos_] != '\\' || s_[pos_ + 1] != 'u')
              fail("unpaired high surrogate in JSON");
            pos_ += 2;
            const uint32_t lo = parse_hex4();
            if (lo < 0xDC00u || lo > 0xDFFFu)
              fail("invalid low surrogate in JSON");
            cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
          } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
            fail("unpaired low surrogate in JSON");
          }
          append_utf8(out, cp);
          break;
        }
        default:
          fail("invalid escape sequence in JSON string");
      }
    }
  }

  std::vector<std::string> parse_string_array() {
    expect('[');
    skip_ws();
    std::vector<std::string> out;
    if (peek() != ']') {
      for (;;) {
        out.push_back(parse_string());
        skip_ws();
        if (peek() == ']') break;
        expect(',');
        skip_ws();
      }
    }
    expect(']');
    return out;
  }

  void skip_number() {
    if (pos_ < s_.size() && s_[pos_] == '-') ++pos_;
    auto is_digit = [](char c) { return c >= '0' && c <= '9'; };
    if (pos_ >= s_.size() || !is_digit(s_[pos_])) fail("invalid JSON number");
    if (s_[pos_] == '0') {
      ++pos_;
    } else {
      while (pos_ < s_.size() && is_digit(s_[pos_])) ++pos_;
    }
    if (pos_ < s_.size() && s_[pos_] == '.') {
      ++pos_;
      if (pos_ >= s_.size() || !is_digit(s_[pos_]))
        fail("invalid JSON number fraction");
      while (pos_ < s_.size() && is_digit(s_[pos_])) ++pos_;
    }
    if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
      ++pos_;
      if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
      if (pos_ >= s_.size() || !is_digit(s_[pos_]))
        fail("invalid JSON number exponent");
      while (pos_ < s_.size() && is_digit(s_[pos_])) ++pos_;
    }
  }

  void skip_value(int depth) {
    if (depth > kMaxDepth) fail("JSON nesting depth exceeds maximum");
    const char ch = peek();
    if (ch == '"') {
      (void)parse_string();
    } else if (ch == '{') {
      ++pos_;
      skip_ws();
      if (peek() != '}') {
        for (;;) {
          (void)parse_string();
          skip_ws();
          expect(':');
          skip_ws();
          skip_value(depth + 1);
          skip_ws();
          if (peek() == '}') break;
          expect(',');
          skip_ws();
        }
      }
      expect('}');
    } else if (ch == '[') {
      ++pos_;
      skip_ws();
      if (peek() != ']') {
        for (;;) {
          skip_value(depth + 1);
          skip_ws();
          if (peek() == ']') break;
          expect(',');
          skip_ws();
        }
      }
      expect(']');
    } else if (ch == 't') {
      expect_literal("true");
    } else if (ch == 'f') {
      expect_literal("false");
    } else if (ch == 'n') {
      expect_literal("null");
    } else {
      skip_number();
    }
  }

  std::string_view s_;
  size_t pos_ = 0;
};

// A path for the compiler's --messages-json file, removed when this goes out
// of scope.
class MessagesFile {
 public:
  MessagesFile() {
    static std::atomic<unsigned> counter{0};
    const auto now =
        std::chrono::steady_clock::now().time_since_epoch().count();
#ifdef _WIN32
    const unsigned long pid = GetCurrentProcessId();
#else
    const unsigned long pid = static_cast<unsigned long>(getpid());
#endif
    path_ = std::filesystem::temp_directory_path() /
            ("stanli-messages-" + std::to_string(pid) + "-" +
             std::to_string(now) + "-" + std::to_string(counter++) + ".json");
  }
  MessagesFile(const MessagesFile&) = delete;
  MessagesFile& operator=(const MessagesFile&) = delete;
  ~MessagesFile() {
    std::error_code ignored;
    std::filesystem::remove(path_, ignored);
  }
  std::string string() const { return path_.u8string(); }

  void read_into(stanli::StancResult& result) const {
    std::ifstream in(path_, std::ios::binary);
    if (!in)
      throw std::runtime_error("the compiler wrote no messages file " +
                               string());
    std::stringstream text;
    text << in.rdbuf();
    std::vector<std::string> warnings = WarningsJsonReader(text.str()).parse();
    result.warnings.insert(result.warnings.end(),
                           std::make_move_iterator(warnings.begin()),
                           std::make_move_iterator(warnings.end()));
  }

 private:
  std::filesystem::path path_;
};

bool is_executable_file(const std::string& path) {
#ifdef _WIN32
  const DWORD attributes = GetFileAttributesW(widen_utf8(path).c_str());
  return attributes != INVALID_FILE_ATTRIBUTES &&
         !(attributes & FILE_ATTRIBUTE_DIRECTORY);
#else
  struct stat info;
  return stat(path.c_str(), &info) == 0 && S_ISREG(info.st_mode) &&
         access(path.c_str(), X_OK) == 0;
#endif
}

}  // namespace

stanli::StancResult run_portable_compiler(const std::string& compiler,
                                          const std::string& model,
                                          const std::string& passes,
                                          bool model_only) {
  const MessagesFile messages;
  std::vector<std::string> args;
  if (model_only) args.push_back("--model-only");
  if (!passes.empty()) args.insert(args.end(), {"--passes", passes});
  args.insert(args.end(), {"--filename", model, "--messages-json",
                           messages.string(), model});
  std::string human_text;
  stanli::StancResult result;
  result.mir = run_compiler(compiler, args, human_text);
  messages.read_into(result);
  return result;
}

std::string executable_directory() {
  std::string path;
#ifdef _WIN32
  std::wstring wide(32768, L'\0');
  const DWORD n =
      GetModuleFileNameW(nullptr, wide.data(), static_cast<DWORD>(wide.size()));
  if (n == 0 || n >= wide.size()) return "";
  const int size =
      WideCharToMultiByte(CP_UTF8, 0, wide.data(), static_cast<int>(n), nullptr,
                          0, nullptr, nullptr);
  if (size <= 0) return "";
  path.assign(static_cast<size_t>(size), '\0');
  WideCharToMultiByte(CP_UTF8, 0, wide.data(), static_cast<int>(n), path.data(),
                      size, nullptr, nullptr);
  const size_t slash = path.find_last_of("\\/");
#else
  char resolved[PATH_MAX];
#ifdef __APPLE__
  uint32_t size = 0;
  _NSGetExecutablePath(nullptr, &size);
  std::string raw(size, '\0');
  if (_NSGetExecutablePath(raw.data(), &size) != 0) return "";
  raw.resize(std::strlen(raw.c_str()));
  path =
      realpath(raw.c_str(), resolved) != nullptr ? std::string(resolved) : raw;
#else
  const ssize_t n = readlink("/proc/self/exe", resolved, sizeof(resolved) - 1);
  if (n <= 0) return "";
  path.assign(resolved, static_cast<size_t>(n));
#endif
  const size_t slash = path.find_last_of('/');
#endif
  return slash == std::string::npos ? "" : path.substr(0, slash);
}

std::string find_portable_compiler(const std::string& directory) {
#ifdef _WIN32
  const char* const name = "stanli-compile.exe";
  const char separator = ';';
  const char slash = '\\';
#else
  const char* const name = "stanli-compile";
  const char separator = ':';
  const char slash = '/';
#endif
  if (!directory.empty()) {
    const std::string beside = directory + slash + name;
    if (is_executable_file(beside)) return beside;
  }
  const char* path = std::getenv("PATH");
  if (path == nullptr) return "";
  const std::string entries = path;
  size_t start = 0;
  while (start <= entries.size()) {
    size_t end = entries.find(separator, start);
    if (end == std::string::npos) end = entries.size();
    const std::string dir = entries.substr(start, end - start);
    if (!dir.empty()) {
      const std::string candidate = dir + slash + name;
      if (is_executable_file(candidate)) return candidate;
    }
    start = end + 1;
  }
  return "";
}

}  // namespace stanli::tooling
