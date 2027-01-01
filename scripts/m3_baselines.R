# Backend de scripts.run_m3_baselines. A entrada contém apenas históricos.
suppressPackageStartupMessages(library(forecast))
if (!requireNamespace("jsonlite", quietly = TRUE)) stop("Instale jsonlite.")
options(warn = 1, digits = 17)
emit <- function(x) {
  cat(jsonlite::toJSON(x, auto_unbox = TRUE, digits = NA, null = "null"), "\n", sep = "")
  flush(stdout())
}
emit(list(R = as.character(getRversion()),
          forecast = as.character(packageVersion("forecast")),
          jsonlite = as.character(packageVersion("jsonlite"))))
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop("Informe o JSON de trabalho.")
job <- jsonlite::fromJSON(args[1], simplifyVector = FALSE)
h <- as.integer(job$horizon)
m <- as.integer(job$period)
cores <- if (.Platform$OS.type == "windows") 1L else as.integer(job$workers)
stopifnot(h >= 1L, m >= 1L, cores >= 1L)

predict_one <- function(x, model) {
  if (model == "SeasonalNaive") {
    fc <- if (m == 1L) forecast::naive(x, h = h) else forecast::snaive(x, h = h)
  } else if (model == "ETS") {
    fit <- forecast::ets(x, model = "ZZZ", ic = "aicc")
    fc <- forecast::forecast(fit, h = h)
  } else if (model == "Theta") {
    fc <- forecast::thetaf(x, h = h)
  } else if (model == "auto.arima") {
    fit <- forecast::auto.arima(x, seasonal = (m > 1L), ic = "aicc",
                                stepwise = TRUE, approximation = FALSE)
    if (is.null(fit$code) || !isTRUE(fit$code == 0)) {
      warning("AUTO_RETRY. Primeiro ajuste sem convergência confirmada. code=",
              paste(fit$code, collapse = ","), ". Nova busca auto.arima com maxit=1000.")
      fit <- forecast::auto.arima(x, seasonal = (m > 1L), ic = "aicc",
                                  stepwise = TRUE, approximation = FALSE,
                                  optim.control = list(maxit = 1000L))
    }
    if (is.null(fit$code) || !isTRUE(fit$code == 0)) {
      stop("Convergência do ARIMA final não confirmada. code=", paste(fit$code, collapse = ","))
    }
    fc <- forecast::forecast(fit, h = h)
  } else stop("Método desconhecido.")
  y <- as.numeric(fc$mean)
  if (length(y) != h || any(!is.finite(y))) stop("Previsão inválida ou incompleta.")
  list(status = "OK", method = as.character(fc$method), prediction = y)
}

run_series <- function(task) {
  stopifnot(setequal(names(task), c("series_id", "history", "models")))
  x <- stats::ts(as.numeric(unlist(task$history)), frequency = m)
  lapply(task$models, function(model) {
    notes <- character()
    t0 <- proc.time()[["elapsed"]]
    ans <- tryCatch(
      withCallingHandlers(predict_one(x, model), warning = function(w) {
        notes <<- c(notes, conditionMessage(w))
        invokeRestart("muffleWarning")
      }),
      error = function(e) list(status = "ERROR", error = conditionMessage(e))
    )
    c(list(series_id = task$series_id, model = model,
           elapsed_s = proc.time()[["elapsed"]] - t0,
           warnings = paste(unique(notes), collapse = " | ")), ans)
  })
}

# O pai escreve uma linha por ajuste. Os trabalhadores nunca escrevem no mesmo arquivo.
pieces <- split(seq_along(job$tasks), ceiling(seq_along(job$tasks) / (4L * cores)))
for (idx in pieces) {
  result <- parallel::mclapply(job$tasks[idx], run_series,
                               mc.cores = min(cores, length(idx)), mc.set.seed = FALSE)
  for (rows in result) {
    if (is.null(rows) || inherits(rows, "try-error")) stop("Trabalhador R interrompido.")
    for (row in rows) emit(row)
  }
}
