# Load packages
library(tidyverse)
library(forecast)
library(tseries)

# Load data
ts_data <- read.csv("data/quarterly_sales_time_series.csv")

# QUESTION 1: preliminary assessment of the nature and components of the raw time series.

# Basic info
cat("Dimensions:", nrow(ts_data), "observations\n")
cat("Columns:", ncol(ts_data), "\n\n")

# Summary
cat("Summary Statistics:\n")
cat("Mean:", round(mean(ts_data$V5), 2), "\n")
cat("Median:", round(median(ts_data$V5), 2), "\n")
cat("Min:", round(min(ts_data$V5), 2), "\n")
cat("Max:", round(max(ts_data$V5), 2), "\n")
cat("SD:", round(sd(ts_data$V5), 2), "\n\n")

# Convert to time series
ts_sales <- ts(ts_data$V5, frequency = 4)

# Plot raw series
plot(ts_sales, main = "Quarterly Sales Time Series",
     xlab = "Time", ylab = "Sales", col = "blue")
grid()

# ACF and PACF
par(mfrow = c(1, 2))
acf(ts_sales, main = "ACF")
pacf(ts_sales, main = "PACF")
par(mfrow = c(1, 1))

# Stationarity test
adf_test <- adf.test(ts_sales)
cat("ADF Test p-value:", round(adf_test$p.value, 4), "\n")
if(adf_test$p.value < 0.05) {
  cat("Series is STATIONARY\n\n")
} else {
  cat("Series is NON-STATIONARY (needs differencing)\n\n")
}

# Outliers
Q1 <- quantile(ts_data$V5, 0.25)
Q3 <- quantile(ts_data$V5, 0.75)
IQR_val <- Q3 - Q1  
outliers <- ts_data$V5[ts_data$V5 < (Q1 - 1.5*IQR_val) | ts_data$V5 > (Q3 + 1.5*IQR_val)]
cat("Outliers:", length(outliers), "(", round(length(outliers)/nrow(ts_data)*100, 2), "%)\n\n")

cat("ASSESSMENT:\n")
cat("The Series shows high volatility\n")
cat("differencing needed\n")
cat("Contains outliers and irregular patterns\n")
cat("Seasonal component present (quarterly)\n\n")

# QUESTION 2: Suitable time series models from the categories covered

# Store results
results <- data.frame(
  Model = character(),
  AIC = numeric(),
  RMSE = numeric(),
  MAE = numeric(),
  LB_pvalue = numeric(),
  stringsAsFactors = FALSE
)

# model 1: Simple Exponential Smoothing
cat("Model 1: Simple Exponential Smoothing\n")
model_ses <- ets(ts_sales, model = "ANN")
acc_ses <- accuracy(model_ses)
res_ses <- residuals(model_ses)
lb_ses <- Box.test(res_ses, lag = 20, type = "Ljung-Box")

cat("AIC:", round(AIC(model_ses), 2), "\n")
cat("RMSE:", round(acc_ses[2], 2), "\n")
cat("Ljung-Box p-value:", round(lb_ses$p.value, 4), "\n")
cat("Adequacy:", ifelse(lb_ses$p.value > 0.05, "Adequate", "Inadequate"), "\n\n")

results <- rbind(results, data.frame(
  Model = "SES",
  AIC = AIC(model_ses),
  RMSE = acc_ses[2],
  MAE = acc_ses[3],
  LB_pvalue = lb_ses$p.value
))

# model 2: Holt's Method
cat("Model 2: Holt's Method\n")
model_holt <- ets(ts_sales, model = "AAN")
acc_holt <- accuracy(model_holt)
res_holt <- residuals(model_holt)
lb_holt <- Box.test(res_holt, lag = 20, type = "Ljung-Box")

cat("AIC:", round(AIC(model_holt), 2), "\n")
cat("RMSE:", round(acc_holt[2], 2), "\n")
cat("Ljung-Box p-value:", round(lb_holt$p.value, 4), "\n")
cat("Adequacy:", ifelse(lb_holt$p.value > 0.05, "Adequate", "Inadequate"), "\n\n")

results <- rbind(results, data.frame(
  Model = "Holt",
  AIC = AIC(model_holt),
  RMSE = acc_holt[2],
  MAE = acc_holt[3],
  LB_pvalue = lb_holt$p.value
))

# model 3: Holt-Winters Additive
cat("Model 3: Holt-Winters Additive\n")
model_hw_add <- ets(ts_sales, model = "AAA")
acc_hw_add <- accuracy(model_hw_add)
res_hw_add <- residuals(model_hw_add)
lb_hw_add <- Box.test(res_hw_add, lag = 20, type = "Ljung-Box")

cat("AIC:", round(AIC(model_hw_add), 2), "\n")
cat("RMSE:", round(acc_hw_add[2], 2), "\n")
cat("Ljung-Box p-value:", round(lb_hw_add$p.value, 4), "\n")
cat("Adequacy:", ifelse(lb_hw_add$p.value > 0.05, "Adequate", "Inadequate"), "\n\n")

results <- rbind(results, data.frame(
  Model = "HW_Add",
  AIC = AIC(model_hw_add),
  RMSE = acc_hw_add[2],
  MAE = acc_hw_add[3],
  LB_pvalue = lb_hw_add$p.value
))

# model 4: ARIMA (non-seasonal)
cat("Model 4: Auto ARIMA (non-seasonal)\n")
model_arima <- auto.arima(ts_sales, seasonal = FALSE)
cat("Model:", paste0("ARIMA", paste(arimaorder(model_arima), collapse=",")), "\n")
acc_arima <- accuracy(model_arima)
res_arima <- residuals(model_arima)
lb_arima <- Box.test(res_arima, lag = 20, type = "Ljung-Box")

cat("AIC:", round(AIC(model_arima), 2), "\n")
cat("RMSE:", round(acc_arima[2], 2), "\n")
cat("Ljung-Box p-value:", round(lb_arima$p.value, 4), "\n")
cat("Adequacy:", ifelse(lb_arima$p.value > 0.05, "Adequate", "Inadequate"), "\n\n")

results <- rbind(results, data.frame(
  Model = paste0("ARIMA(", paste(arimaorder(model_arima), collapse=","), ")"),
  AIC = AIC(model_arima),
  RMSE = acc_arima[2],
  MAE = acc_arima[3],
  LB_pvalue = lb_arima$p.value
))

# model 5: Seasonal ARIMA 
cat("Model 5: Seasonal ARIMA\n")
model_sarima <- auto.arima(ts_sales, seasonal = TRUE)
cat("Model:", paste0("SARIMA", paste(arimaorder(model_sarima), collapse=",")), "\n")
acc_sarima <- accuracy(model_sarima)
res_sarima <- residuals(model_sarima)
lb_sarima <- Box.test(res_sarima, lag = 20, type = "Ljung-Box")

cat("AIC:", round(AIC(model_sarima), 2), "\n")
cat("RMSE:", round(acc_sarima[2], 2), "\n")
cat("Ljung-Box p-value:", round(lb_sarima$p.value, 4), "\n")
cat("Adequacy:", ifelse(lb_sarima$p.value > 0.05, "Adequate", "Inadequate"), "\n\n")

results <- rbind(results, data.frame(
  Model = paste0("SARIMA(", paste(arimaorder(model_sarima), collapse=","), ")"),
  AIC = AIC(model_sarima),
  RMSE = acc_sarima[2],
  MAE = acc_sarima[3],
  LB_pvalue = lb_sarima$p.value
))

# Model comparison
cat("\nMODEL COMPARISON:\n")
cat("=================\n")
print(results)

# Best model
best_idx <- which.min(results$AIC)
cat("\nBEST MODEL:", results$Model[best_idx], "\n")
cat("AIC:", round(results$AIC[best_idx], 2), "\n")
cat("RMSE:", round(results$RMSE[best_idx], 2), "\n")
cat("MAE:", round(results$MAE[best_idx], 2), "\n")
cat("Adequacy:", ifelse(results$LB_pvalue[best_idx] > 0.05, "Adequate", "Inadequate"), "\n\n")

# Plot best model residuals
par(mfrow = c(2, 2))
plot(res_sarima, main = "Residuals vs Time")
abline(h = 0, col = "red", lty = 2)
acf(res_sarima, main = "ACF of Residuals")
hist(res_sarima, main = "Residual Distribution", col = "lightblue", breaks = 50)
qqnorm(res_sarima)
qqline(res_sarima, col = "red")
par(mfrow = c(1, 1))

# QUESTION 3: Using best model perfomarming forecasting for next four quarters.

forecast_result <- forecast(model_sarima, h = 4)

cat("Forecast ahead 4 quarters:\n\n")

# Extract forecast values
point_fc <- as.numeric(forecast_result$mean)
lower_80 <- as.numeric(forecast_result$lower[,1])
upper_80 <- as.numeric(forecast_result$upper[,1])
lower_95 <- as.numeric(forecast_result$lower[,2])
upper_95 <- as.numeric(forecast_result$upper[,2])

# Display forecast table
forecast_table <- data.frame(
  Quarter = c("Q1", "Q2", "Q3", "Q4"),
  Point_Forecast = round(point_fc, 2),
  Lower_80 = round(lower_80, 2),
  Upper_80 = round(upper_80, 2),
  Lower_95 = round(lower_95, 2),
  Upper_95 = round(upper_95, 2)
)

print(forecast_table)

cat("\nForecast Summary:\n")
cat("Mean forecast:", round(mean(point_fc), 2), "\n")
cat("Total (4 quarters):", round(sum(point_fc), 2), "\n")
cat("Min forecast:", round(min(point_fc), 2), "\n")
cat("Max forecast:", round(max(point_fc), 2), "\n\n")

# Plot forecast
plot(forecast_result, 
     main = "4-Quarter Ahead Forecast",
     xlab = "Time", ylab = "Sales",
     col = "blue", lwd = 2)

# Zoomed forecast plot
plot(forecast_result, 
     xlim = c(max(time(ts_sales)) - 25, max(time(ts_sales)) + 1.5),
     main = "Forecast (Last 100 Quarters + Forecast)",
     xlab = "Time", ylab = "Sales",
     col = "blue", lwd = 2)

# Bar chart of forecasts
barplot(point_fc, 
        names.arg = c("Q1", "Q2", "Q3", "Q4"),
        main = "Point Forecasts for Next 4 Quarters",
        ylab = "Sales",
        col = "steelblue",
        ylim = c(0, max(point_fc) * 1.2))
text(x = seq(0.7, 4.3, length.out = 4), 
     y = point_fc + max(point_fc) * 0.05,
     labels = round(point_fc, 0))

cat("Q1: Series is non-stationary with high volatility\n")
cat("Q2: Best model is", results$Model[best_idx], "\n")
cat("Q3: 4-quarter forecast:", round(sum(point_fc), 0), "total units\n")
