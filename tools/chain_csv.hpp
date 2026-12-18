#pragma once

#include "csv_writer.hpp"

#include <array>
#include <cstdint>
#include <memory>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <fcntl.h>
#include <io.h>
#endif

namespace stanli::tooling {

// Per-chain CSV ordering without retaining a second draw matrix. A chain
// whose output position is already known streams directly to `direct`.
// Other chains format once into buffered, automatically deleted files and
// are copied in order. `digits` is the significant digits of every value.
class ChainCsv {
 public:
  explicit ChainCsv(std::FILE* direct, int digits = 17)
      : file_(direct ? direct : temporary(), Closer{!direct}),
        writer_(file_.get(), digits) {}

  CsvWriter& writer() { return writer_; }
  void finish() { writer_.flush(); }

  // Copies a buffered chain's rows to `output`, after the chains before it.
  void copy_to(std::FILE* output) {
    if (file_.get() == output) return;
    if (std::fflush(file_.get()) || std::fseek(file_.get(), 0, SEEK_SET))
      throw std::runtime_error("cannot rewind chain CSV");
    std::array<char, 65536> buffer;
    while (const size_t n =
               std::fread(buffer.data(), 1, buffer.size(), file_.get()))
      if (std::fwrite(buffer.data(), 1, n, output) != n)
        throw std::runtime_error("CSV output write failed");
    if (std::ferror(file_.get()))
      throw std::runtime_error("chain CSV read failed");
  }

 private:
  struct Closer {
    bool owned;
    void operator()(std::FILE* file) const {
      if (owned && file) std::fclose(file);
    }
  };

  static std::FILE* temporary() {
#ifdef _WIN32
    // MSVC tmpfile uses the drive root. Respect the user's temporary folder
    // and delete the file when its handle closes, including error unwinding.
    wchar_t directory[MAX_PATH], path[MAX_PATH];
    const DWORD n = GetTempPathW(MAX_PATH, directory);
    if (n == 0 || n >= MAX_PATH ||
        !GetTempFileNameW(directory, L"sli", 0, path))
      throw std::runtime_error("cannot create chain CSV temporary file");
    HANDLE handle = CreateFileW(
        path, GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_EXISTING,
        FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE, nullptr);
    if (handle == INVALID_HANDLE_VALUE) {
      DeleteFileW(path);
      throw std::runtime_error("cannot open chain CSV temporary file");
    }
    const int fd = _open_osfhandle(reinterpret_cast<intptr_t>(handle),
                                   _O_BINARY | _O_RDWR);
    if (fd == -1) {
      CloseHandle(handle);
      throw std::runtime_error("cannot attach chain CSV descriptor");
    }
    std::FILE* file = _fdopen(fd, "w+b");
    if (!file) _close(fd);
#else
    std::FILE* file = std::tmpfile();
#endif
    if (!file) throw std::runtime_error("cannot open chain CSV temporary file");
    return file;
  }

  std::unique_ptr<std::FILE, Closer> file_;
  CsvWriter writer_;
};

}  // namespace stanli::tooling
