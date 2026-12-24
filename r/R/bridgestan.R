#' @keywords internal
#' @noRd
stanli_build_id <- function() {
  load_runtime()
  .Call("stanli_r_build_id")
}

#' A model as BridgeStan data
#'
#' Stanli's runtime exposes BridgeStan's C interface, so a BridgeStan client
#' can sample a stanli model without a C++ toolchain. The client loads
#' the runtime library (`stanli_runtime_info()$path`) as the model library and
#' passes the string this
#' function returns as the model's data. The string is the model's data
#' object with one added key, `"__stanli"`, holding the runtime build id,
#' the compiled model and its name. The runtime refuses a payload whose
#' build id is not its own.
#'
#' @param model A `stanli_model`.
#' @return A single JSON string.
#' @export
bridgestan_data <- function(model) {
  if (!inherits(model, "stanli_model"))
    stop("model must be a stanli_model", call. = FALSE)
  load_runtime()
  # build_model() keeps every model's MIR as its source.
  .Call("stanli_r_model_bridgestan_data", model$ptr, model$source$data_json,
        model$source$code, model$model_name, !is.null(model$whitening))
}
