plot_resid <- function(x, y, slope = TRUE) {
  m <- lm(y ~ 1 + I(as.integer(slope) * x))
  d <- data.frame(res = m$residuals, fit = m$fitted.values, x = x, y = y)
  intercept <- m$coefficients[1]
  slope = ifelse(is.na(m$coefficients[2]), 0, m$coefficients[2])
  ggplot(d, aes(x, y)) +
    geom_point() +
    geom_segment(aes(x = x, y = fit, xend = x, yend = y), linetype = 2, linewidth = 0.6) +
    geom_abline(slope = slope, intercept = intercept, linewidth = 1, color = 'blue')
}

generate_correlated <- function(rho, n = 20, colnames = NULL) {
  y <- runif(n)
  x <- runif(n)
  y.perp <- residuals(lm(x ~ y))
  y.cor <- rho * sd(y.perp) * y + y.perp * sd(y) * sqrt(1 - rho^2)
  return(data.frame(x1 = y, x2 = y.cor))
}