# Figures: Fig. 2; Extended Data Fig. 3; Supplementary Figs. 3-4
# Score gene sets with the GSVA 2.0 parameter-object API or legacy GSVA.

run_gsva <- function(exprMat, geneSets, method = "gsva", kcdf = "Gaussian", verbose = TRUE) {
  exprMat <- as.matrix(exprMat)
  storage.mode(exprMat) <- "double"
  if (any(!is.finite(exprMat))) stop("GSVA expression matrix contains non-finite values.")
  if ("gsvaParam" %in% getNamespaceExports("GSVA")) {
    param <- switch(method,
      gsva = GSVA::gsvaParam(exprMat, geneSets, kcdf = kcdf),
      ssgsea = GSVA::ssgseaParam(exprMat, geneSets, normalize = TRUE),
      stop("Supported scoring methods are gsva and ssgsea.")
    )
    return(GSVA::gsva(param, verbose = verbose))
  }
  GSVA::gsva(expr = exprMat, gset.idx.list = geneSets, method = method,
             kcdf = kcdf, ssgsea.norm = TRUE, verbose = verbose)
}
