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
#' @param data Optional data (a list, JSON string, or path to a JSON file).
#'   Required when `model` has no `transformed data` RNG and was originally
#'   built from in-memory data rather than a file path.
#' @return A single JSON string.
#' @export
bridgestan_data <- function(model, data = NULL) {
  if (!inherits(model, "stanli_model"))
    stop("model must be a stanli_model", call. = FALSE)
  load_runtime()
  mir <- model$source$code
  if (is.null(mir))
    stop("this model no longer retains its MIR source (fits do not embed ",
         "model source); pass the live stanli_model returned by stanli_model()",
         call. = FALSE)
  data_json <- if (!is.null(data)) {
    resolve_model_data_json(data, mir)
  } else if (!is.null(model$source$data_json)) {
    model$source$data_json
  } else if (!is.null(model$source$data_file)) {
    read_verified_data_file(model$source, "; pass data = to bridgestan_data()")
  } else {
    stop("this model did not retain its in-memory data JSON (it has no ",
         "transformed data RNG); pass data = to bridgestan_data()",
         call. = FALSE)
  }
  .Call("stanli_r_model_bridgestan_data", model$ptr, data_json,
        mir, model$model_name, !is.null(model$whitening))
}
