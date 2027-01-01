# Prints the libraries that stanli.so links: SUNDIALS from StanHeaders, then
# RcppParallel's TBB. CVODES/IDAS/KINSOL come from StanHeaders so their
# printing (stderr, sprintf) is not among this package's symbols; the minimal
# ARKODE ERKStep subset is staged under src/sundials/arkode_src/ with stdio
# neutralized because StanHeaders does not ship arkode/.
#
# On Unix, StanHeaders installs SUNDIALS as the static lib/libStanHeaders.a.
# On Windows it installs only libs/<arch>/StanHeaders.dll, which exports
# SUNDIALS, and stanli.dll links to that DLL as rstan's models do (-L...
# -lStanHeaders). NAMESPACE imports StanHeaders, so R loads StanHeaders.dll
# before stanli.dll, and Windows resolves stanli.dll's imports from it.
#
# On Unix, configure substitutes the output into src/Makevars, so a path is
# quoted and may contain spaces. On Windows, src/Makevars.win runs this in
# backticks, where the shell would keep quotes literally, so a path is
# printed unquoted in its short form, which has no spaces.
#
# When cross-compiling for Emscripten (webR), R runs on the host OS, so
# configure passes the compiler's target triple as the first argument. On
# Emscripten, only an archive whose object members are WebAssembly objects
# (\x00asm) may be passed to wasm-ld; host ELF/Mach-O/LTO bitcode archives
# fail the link.
args <- commandArgs(trailingOnly = TRUE)
target <- if (length(args) >= 1L && nzchar(args[[1L]])) {
  args[[1L]]
} else {
  R.version[["os"]]
}
emscripten <- grepl("emscripten", target, fixed = TRUE)
windows <- .Platform[["OS.type"]] == "windows"
arch <- .Platform[["r_arch"]]
build_path <- function(path) {
  if (windows) chartr("\\", "/", utils::shortPathName(path)) else shQuote(path)
}
is_wasm_archive <- function(path) {
  tryCatch({
    fsize <- file.info(path)$size
    if (is.na(fsize) || !is.finite(fsize) || fsize < 8) return(FALSE)
    con <- file(path, "rb")
    on.exit(close(con), add = TRUE)
    magic <- readBin(con, "raw", n = 8L)
    if (!identical(magic, charToRaw("!<arch>\n"))) return(FALSE)
    pos <- 8
    wasm_magic <- as.raw(c(0x00, 0x61, 0x73, 0x6d))
    trailer <- as.raw(c(0x60, 0x0a))
    meta_names <- c("/", "//", "/SYM64/", "__.SYMDEF", "__.SYMDEF SORTED")
    saw_object <- FALSE
    while (pos < fsize) {
      if (pos + 60 > fsize) return(FALSE)
      seek(con, where = pos, origin = "start")
      hdr <- readBin(con, "raw", n = 60L)
      if (length(hdr) < 60L) return(FALSE)
      if (!identical(hdr[59L:60L], trailer)) return(FALSE)
      name_raw <- hdr[1L:16L]
      size_raw <- hdr[49L:58L]
      if (any(name_raw == as.raw(0L)) || any(size_raw == as.raw(0L))) {
        return(FALSE)
      }
      name <- trimws(rawToChar(name_raw))
      size_str <- trimws(rawToChar(size_raw))
      if (!grepl("^[0-9]+$", size_str)) return(FALSE)
      size <- suppressWarnings(as.numeric(size_str))
      if (is.na(size) || !is.finite(size) || size < 0 ||
          pos + 60 + size > fsize) {
        return(FALSE)
      }
      body_offset <- pos + 60
      ext_len <- 0
      if (startsWith(name, "#1/")) {
        ext_str <- substring(name, 4L)
        if (!grepl("^[0-9]+$", ext_str)) return(FALSE)
        ext_len <- suppressWarnings(as.numeric(ext_str))
        if (is.na(ext_len) || !is.finite(ext_len) || ext_len < 0 ||
            ext_len > size) {
          return(FALSE)
        }
        if (ext_len > 0) {
          ext_raw <- readBin(con, "raw", n = as.integer(ext_len))
          if (length(ext_raw) < ext_len) return(FALSE)
          nul <- which(ext_raw == as.raw(0L))
          if (length(nul)) ext_raw <- ext_raw[seq_len(nul[[1L]] - 1L)]
          name <- rawToChar(ext_raw)
        }
        body_offset <- body_offset + ext_len
      }
      if (!(name %in% meta_names)) {
        if (size - ext_len < 4) return(FALSE)
        seek(con, where = body_offset, origin = "start")
        obj_magic <- readBin(con, "raw", n = 4L)
        if (!identical(obj_magic, wasm_magic)) return(FALSE)
        saw_object <- TRUE
      }
      pos <- pos + 60 + size + (size %% 2)
    }
    saw_object
  }, error = function(e) FALSE)
}
stan_headers_candidates <- function() {
  paths <- character()
  if (emscripten) {
    webr_root <- Sys.getenv("WEBR_ROOT", "")
    if (nzchar(webr_root)) {
      paths <- c(
        paths,
        file.path(webr_root, "wasm", "lib", "libStanHeaders.a"),
        Sys.glob(file.path(webr_root, "wasm", "R-*", "lib", "R", "library",
                           "StanHeaders", "lib", "libStanHeaders.a"))
      )
    }
    lib_dirs <- .libPaths()
    if (nzchar(arch)) {
      paths <- c(paths, file.path(lib_dirs, "StanHeaders", "lib", arch,
                                  "libStanHeaders.a"))
    }
    paths <- c(paths, file.path(lib_dirs, "StanHeaders", "lib",
                                "libStanHeaders.a"))
  } else {
    if (nzchar(arch)) {
      paths <- c(paths, system.file("lib", arch, "libStanHeaders.a",
                                    package = "StanHeaders"))
    }
    paths <- c(paths, system.file("lib", "libStanHeaders.a",
                                  package = "StanHeaders"))
  }
  unique(paths[nzchar(paths) & file_test("-f", paths)])
}
candidates <- stan_headers_candidates()
if (emscripten) {
  wasm_libs <- Filter(is_wasm_archive, candidates)
  if (length(wasm_libs) > 0L) {
    cat(build_path(wasm_libs[[1L]]), "")
  } else {
    message("stanli: no WebAssembly libStanHeaders.a found; omitting ",
            "host archive for Emscripten side-module link")
  }
} else if (length(candidates) > 0L) {
  cat(build_path(candidates[[1L]]), "")
} else if (windows && nzchar(dll <- system.file("libs", arch, "StanHeaders.dll",
                                                package = "StanHeaders"))) {
  cat(paste0("-L", build_path(dirname(dll))), "-lStanHeaders ")
} else {
  stop("StanHeaders provides neither lib/libStanHeaders.a nor, on Windows, ",
       "libs/StanHeaders.dll", call. = FALSE)
}
# On Linux this prints nothing: RcppParallel's .onLoad loads its libtbb with
# local = FALSE, and NAMESPACE imports RcppParallel, so TBB's symbols are
# global before R loads stanli.so. Emscripten (webR) builds single-threaded
# without TBB (configure undefines STAN_THREADS).
if (!emscripten) {
  RcppParallel::RcppParallelLibs()
}
