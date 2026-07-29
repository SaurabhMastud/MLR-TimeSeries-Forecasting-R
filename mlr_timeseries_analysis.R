# ============================================================
# MULTIPLE LINEAR REGRESSION + TIME SERIES FORECASTING
# ============================================================
# Purpose: This project looks at data to find patterns and make predictions.
# Run from the repo root: Rscript mlr_timeseries_analysis.R
# ============================================================

# ---- 1. GETTING READY ----

# First, we need to load the tools (packages) we will use.
# If we don't have them, we will install them.
my_packages <- c("tidyverse", "janitor", "GGally", "car", 
                 "lmtest", "performance", "see", "forecast", 
                 "ggfortify", "e1071")

# Check if we need to install any packages
new_packages <- my_packages[!my_packages %in% installed.packages()]
if(length(new_packages) > 0) {
  install.packages(new_packages)
}

# Load all the packages so we can use them
lapply(my_packages, library, character.only = TRUE)

# Create a folder called "figures" to save our pictures
# showWarnings = FALSE means don't complain if it already exists
dir.create("figures", showWarnings = FALSE)

# ---- 2. PREPARING THE DATA ----

# Load our data from the CSV file
# clean_names() makes the column names easy to read (like "Variable Name" becomes "variable_name")
my_data <- read_csv("data/mlr5.csv") %>% clean_names()

# The column 'x3' is a category (like Group A, Group B), not a number.
# So we tell R to treat it as a "factor" (category).
my_data <- my_data %>% mutate(x3 = as.factor(x3))

# We set a "seed" number so that our random choices are the same every time we run this.
# We are using the student ID as the seed.
my_student_id <- 24244155
set.seed(my_student_id)

# Now we split our data into two parts:
# 1. Training Data (70%): To teach the model.
# 2. Test Data (30%): To test how good the model is later.

# Count how many rows (observations) we have
total_rows <- nrow(my_data)

# Pick random rows for training (70% of them)
training_indices <- sample(1:total_rows, size = floor(0.7 * total_rows))

# Create the two datasets
training_data <- my_data[training_indices, ]
test_data     <- my_data[-training_indices, ]

# ---- 3. BUILDING REGRESSION MODELS ----

# Model 1: The "Full" Model
# We are trying to predict 'y' using x1, x2, and x3.
full_model <- lm(y ~ x1 + x2 + x3, data = training_data)

# Show the results of the full model
cat("\n========== MODEL 1: USING ALL VARIABLES (x1, x2, x3) ==========\n")
print(summary(full_model))

# Show the "Confidence Intervals" (the range where the true values likely are)
cat("\n--- 95% Confidence Intervals ---\n")
print(confint(full_model))

# Model 2: The "Reduced" Model
# Now we try a simpler model using ONLY the numbers (x1 and x2), ignoring the category x3.
reduced_model <- lm(y ~ x1 + x2, data = training_data)

# Show the results of the simpler model
cat("\n========== MODEL 2: USING ONLY NUMBERS (x1, x2) ==========\n")
print(summary(reduced_model))
cat("\n--- 95% Confidence Intervals ---\n")
print(confint(reduced_model))

# Compare the two models to see if adding x3 actually helped.
# The ANOVA test checks if the more complex model is significantly better.
cat("\n========== COMPARING THE TWO MODELS ==========\n")
cat("\nIs the Full Model significantly better than the Reduced Model?\n")
print(anova(reduced_model, full_model))

# ---- Descriptive Statistics (Understanding the Data) ----

# Basic summary of the training data
cat("\n--- BASIC SUMMARY OF DATA ---\n")
print(summary(training_data))

# Calculate detailed statistics for the number columns (mean, median, etc.)
cat("\n--- DETAILED STATISTICS FOR NUMBERS ---\n")
stats_table <- training_data %>%
  summarise(
    across(where(is.numeric), list(
      average = mean,
      std_dev = sd,
      median_val = median,
      minimum = min,
      maximum = max,
      skewness = ~e1071::skewness(.), # Measures if data leans to one side
      kurtosis = ~e1071::kurtosis(.)  # Measures if data has heavy tails
    ))
  ) %>%
  # Rearrange the table to look nice
  pivot_longer(everything(), names_to = c("variable", "statistic"), names_sep = "_") %>%
  pivot_wider(names_from = statistic, values_from = value)

print(stats_table)

# Count how many items are in each category of x3
cat("\n--- COUNTS FOR CATEGORY x3 ---\n")
print(table(training_data$x3))

# ---- Making Pictures (Plots) ----

# 1. Histogram of 'y' (The thing we want to predict)
plot_y <- ggplot(my_data, aes(x = y)) +
  geom_histogram(bins = 30, fill = "blue", alpha = 0.7) +
  labs(title = "Distribution of y (Response Variable)") +
  theme_minimal() +
  theme(panel.border = element_rect(color = "black", fill = NA, linewidth = 1))
ggsave("figures/hist_y.png", plot = plot_y)

# 2. Histogram of 'x1'
plot_x1 <- ggplot(my_data, aes(x = x1)) +
  geom_histogram(bins = 25, fill = "red", alpha = 0.7) +
  labs(title = "Distribution of x1") +
  theme_minimal() +
  theme(panel.border = element_rect(color = "black", fill = NA, linewidth = 1))
ggsave("figures/hist_x1.png", plot = plot_x1)

# 3. Histogram of 'x2'
plot_x2 <- ggplot(my_data, aes(x = x2)) +
  geom_histogram(bins = 25, fill = "green", alpha = 0.7) +
  labs(title = "Distribution of x2") +
  theme_minimal() +
  theme(panel.border = element_rect(color = "black", fill = NA, linewidth = 1))
ggsave("figures/hist_x2.png", plot = plot_x2)

# 4. Boxplot of 'y' for each category in 'x3'
plot_box <- ggplot(my_data, aes(x = x3, y = y, fill = x3)) +
  geom_boxplot() +
  labs(title = "Boxplot: How y changes with category x3") +
  theme_minimal() +
  theme(panel.border = element_rect(color = "black", fill = NA, linewidth = 1))
ggsave("figures/boxplot_y_by_x3.png", plot = plot_box)

# ---- Checking Relationships ----

# Scatter plot: y vs x1
plot_scatter_1 <- ggplot(my_data, aes(x = x1, y = y)) +
  geom_point() +
  geom_smooth(method = "lm", se = TRUE) + # Add the regression line
  labs(title = "Relationship between y and x1") +
  theme_minimal() +
  theme(panel.border = element_rect(color = "black", fill = NA, linewidth = 1))
ggsave("figures/scatter_y_x1.png", plot = plot_scatter_1)

# Scatter plot: y vs x2
plot_scatter_2 <- ggplot(my_data, aes(x = x2, y = y)) +
  geom_point() +
  geom_smooth(method = "lm", se = TRUE) + # Add the regression line
  labs(title = "Relationship between y and x2") +
  theme_minimal() +
  theme(panel.border = element_rect(color = "black", fill = NA, linewidth = 1))
ggsave("figures/scatter_y_x2.png", plot = plot_scatter_2)

# Pair plot: Check everything against everything
# This pair plot gives a detailed visual representation of the relationship 
# between variables x1, x2, and y in the dataset.
# 
# INTERPRETATION:
# - Diagonal plots: Show how x1, x2, and y are distributed.
#   This helps us find outliers and check if the data is normal.
# 
# - Off-diagonal plots show paired relationships:
#   * x1 and x2: No apparent continuous pattern, showing low connection.
#   * x1 and y: Positive linear correlation, indicating x1 has a major effect on y.
#   * x2 and y: No clear pattern between x2 and y.
plot_pairs <- ggpairs(my_data %>% select(y, x1, x2),
                      lower = list(continuous = wrap("points", color = "steelblue", alpha = 0.6)),
                      upper = list(continuous = wrap("points", color = "steelblue", alpha = 0.6)),
                      diag = list(continuous = wrap("barDiag", fill = "steelblue", color = "white"))) +
  theme_minimal() +
  theme(
    panel.border = element_rect(color = "black", fill = NA, linewidth = 1),
    panel.grid.major = element_blank(),
    panel.grid.minor = element_blank(),
    axis.text.x = element_text(size = 8),
    axis.text.y = element_text(size = 8),
    axis.title = element_blank(),
    strip.text = element_blank(),
    plot.title = element_blank()
  )

ggsave("figures/pairplot.png", plot = plot_pairs, width = 10, height = 10, dpi = 300)

# ========================================================
# DETAILED SCATTER PLOTS (With Confidence Bands)
# ========================================================

# Detailed plot for x1
plot_slope_x1 <- ggplot(training_data, aes(x = x1, y = y)) +
  geom_point(alpha = 0.5) +
  geom_smooth(method = "lm", se = TRUE, color = "red", fill = "blue", alpha = 0.2) +
  labs(title = "Regression Line: y vs x1",
       subtitle = "Red line is the prediction. Blue area is where we are 95% sure the line is.",
       x = "Predictor x1", y = "Response y") +
  theme_minimal() +
  theme(panel.border = element_rect(color = "black", fill = NA, linewidth = 1))
ggsave("figures/detailed_scatter_x1.png", plot = plot_slope_x1)

# Detailed plot for x2
plot_slope_x2 <- ggplot(training_data, aes(x = x2, y = y)) +
  geom_point(alpha = 0.5) +
  geom_smooth(method = "lm", se = TRUE, color = "red", fill = "blue", alpha = 0.2) +
  labs(title = "Regression Line: y vs x2",
       subtitle = "Red line is the prediction. Blue area is where we are 95% sure the line is.",
       x = "Predictor x2", y = "Response y") +
  theme_minimal() +
  theme(panel.border = element_rect(color = "black", fill = NA, linewidth = 1))
ggsave("figures/detailed_scatter_x2.png", plot = plot_slope_x2)

# ---- CHECKING MODEL ASSUMPTIONS (Diagnostics) ----

# We need to check if our model is valid. There are 4 main rules (assumptions).

cat("\n========== CHECKING ASSUMPTIONS (FULL MODEL) ==========\n")

# 1. Homoscedasticity: Is the variance of errors constant?
# We use the Breusch-Pagan Test.
cat("\n--- Test 1: Is the error variance constant? (Breusch-Pagan) ---\n")
print(bptest(full_model))

# 2. Normality: Are the errors normally distributed (bell curve)?
# We use the Shapiro-Wilk Test.
cat("\n--- Test 2: Are errors normal? (Shapiro-Wilk) ---\n")
print(shapiro.test(residuals(full_model)))

# 3. Independence: Are the errors independent of each other?
# We use the Durbin-Watson Test.
cat("\n--- Test 3: Are errors independent? (Durbin-Watson) ---\n")
print(dwtest(full_model))

# 4. Multicollinearity: Are predictors too correlated with each other?
# We use VIF (Variance Inflation Factor).
cat("\n--- Test 4: Are predictors too similar? (VIF) ---\n")
print(vif(full_model))

# Now do the same checks for the Reduced Model
cat("\n========== CHECKING ASSUMPTIONS (REDUCED MODEL) ==========\n")
cat("\n--- Breusch-Pagan Test ---\n")
print(bptest(reduced_model))
cat("\n--- Shapiro-Wilk Test ---\n")
print(shapiro.test(residuals(reduced_model)))
cat("\n--- Durbin-Watson Test ---\n")
print(dwtest(reduced_model))
cat("\n--- VIF ---\n")
print(vif(reduced_model))

# ---- DIAGNOSTIC PLOTS (Visual Checks) ----

# Plot 1: Residuals vs Fitted
# We want to see random dots. No patterns.
plot_resid <- ggplot(data.frame(fitted = fitted(full_model), resid = residuals(full_model)),
                     aes(x = fitted, y = resid)) +
  geom_point() +
  geom_hline(yintercept = 0, color = "red") +
  labs(title = "Residuals vs Fitted (Check for Patterns)") +
  theme_minimal() +
  theme(panel.border = element_rect(color = "black", fill = NA, linewidth = 1))
ggsave("figures/diagnostic_residuals.png", plot = plot_resid)

# Plot 2: Q-Q Plot
# We want the dots to follow the red line.
plot_qq <- ggplot(data.frame(resid = residuals(full_model)), aes(sample = resid)) +
  stat_qq() +
  stat_qq_line(color = "red") +
  labs(title = "Q-Q Plot (Check for Normality)") +
  theme_minimal() +
  theme(panel.border = element_rect(color = "black", fill = NA, linewidth = 1))
ggsave("figures/diagnostic_qq.png", plot = plot_qq)

# Plot 3: Scale-Location
# Checks if spread is the same across the range.
plot_scale <- ggplot(data.frame(fitted = fitted(full_model), 
                                sqrt_resid = sqrt(abs(rstandard(full_model)))),
                     aes(x = fitted, y = sqrt_resid)) +
  geom_point() +
  geom_smooth(se = FALSE, color = "red") +
  labs(title = "Scale-Location Plot") +
  theme_minimal() +
  theme(panel.border = element_rect(color = "black", fill = NA, linewidth = 1))
ggsave("figures/diagnostic_scale_location.png", plot = plot_scale)

# Plot 4: Residuals vs Leverage
# Checks for influential points that pull the regression line.
plot_leverage <- ggplot(data.frame(leverage = hatvalues(full_model), 
                                   std_resid = rstandard(full_model)),
                        aes(x = leverage, y = std_resid)) +
  geom_point() +
  geom_smooth(se = FALSE, color = "red") +
  labs(title = "Residuals vs Leverage") +
  theme_minimal() +
  theme(panel.border = element_rect(color = "black", fill = NA, linewidth = 1))
ggsave("figures/diagnostic_leverage.png", plot = plot_leverage)

# ---- FINDING OUTLIERS (Cook's Distance) ----

cat("\n========== LOOKING FOR OUTLIERS ==========\n")

# Cook's Distance tells us how much one point changes the model.
cooks_dist <- cooks.distance(full_model)

# We set a "threshold". If a point is higher than this, it's influential.
# A common rule is 4 divided by the number of rows.
threshold_val <- 4 / nrow(training_data)

# Find which points are above the threshold
bad_points <- which(cooks_dist > threshold_val)
num_bad_points <- length(bad_points)

cat("Threshold used:", round(threshold_val, 4), "\n")
cat("Number of influential points found:", num_bad_points, "\n")

if(num_bad_points > 0) {
  cat("\n--- List of Influential Points ---\n")
  print(data.frame(
    Row_Index = bad_points,
    Cooks_Value = round(cooks_dist[bad_points], 4)
  ))
}

# Plot Cook's Distance
plot_cooks <- ggplot(data.frame(index = 1:length(cooks_dist), value = cooks_dist),
                     aes(x = index, y = value)) +
  geom_bar(stat = "identity", width = 0.5, fill = "blue") +
  geom_hline(yintercept = threshold_val, color = "red", linetype = "dashed") +
  labs(title = "Cook's Distance (Outlier Detection)",
       subtitle = "Points above the red line are influential",
       x = "Observation Number", y = "Cook's Distance") +
  theme_minimal() +
  theme(panel.border = element_rect(color = "black", fill = NA, linewidth = 1))
ggsave("figures/diagnostic_cooks_distance.png", plot = plot_cooks)

# ---- TESTING THE MODEL ACCURACY ----

# Now we use the Test Data (which the model has never seen) to see how good it is.

# 1. Predict using Full Model
predictions_full <- predict(full_model, newdata = test_data)

# Calculate errors
errors_full <- test_data$y - predictions_full

# Calculate metrics
rmse_full <- sqrt(mean(errors_full^2)) # Root Mean Squared Error
mae_full  <- mean(abs(errors_full))    # Mean Absolute Error
r2_full   <- cor(test_data$y, predictions_full)^2 # R-Squared
mape_full <- mean(abs(errors_full / test_data$y)) * 100 # Percentage Error

cat("\n========== TEST RESULTS: FULL MODEL ==========\n")
cat("RMSE (Average Error):", round(rmse_full, 4), "\n")
cat("MAE (Absolute Error):", round(mae_full, 4), "\n")
cat("R-Squared (Accuracy):", round(r2_full, 4), "\n")
cat("MAPE (Percentage Error):", round(mape_full, 2), "%\n")

# 2. Predict using Reduced Model
predictions_reduced <- predict(reduced_model, newdata = test_data)
errors_reduced <- test_data$y - predictions_reduced

rmse_reduced <- sqrt(mean(errors_reduced^2))
mae_reduced  <- mean(abs(errors_reduced))
r2_reduced   <- cor(test_data$y, predictions_reduced)^2
mape_reduced <- mean(abs(errors_reduced / test_data$y)) * 100

cat("\n========== TEST RESULTS: REDUCED MODEL ==========\n")
cat("RMSE (Average Error):", round(rmse_reduced, 4), "\n")
cat("MAE (Absolute Error):", round(mae_reduced, 4), "\n")
cat("R-Squared (Accuracy):", round(r2_reduced, 4), "\n")
cat("MAPE (Percentage Error):", round(mape_reduced, 2), "%\n")

# Compare them side-by-side
comparison_table <- data.frame(
  Model_Name = c("Full Model (with x3)", "Reduced Model (without x3)"),
  RMSE = c(rmse_full, rmse_reduced),
  MAE = c(mae_full, mae_reduced),
  R_Squared = c(r2_full, r2_reduced),
  MAPE = c(mape_full, mape_reduced)
)

cat("\n========== FINAL COMPARISON ==========\n")
print(comparison_table)

# ============================================================
# PART 2: TIME SERIES ANALYSIS
# ============================================================

# ---- 4. PREPARING TIME SERIES DATA ----

# Load the time series file
ts_raw_data <- read_csv("data/ts5.csv") %>% clean_names()

# Convert the data into a "Time Series" object
# Use just the x values without frequency specification
my_time_series <- ts(ts_raw_data$x)

# Split into Train and Test
# We will use the last 30% for testing.
total_points <- length(my_time_series)
test_points  <- floor(0.3 * total_points)

# Create the two parts as time series objects
ts_train <- ts(as.numeric(my_time_series[1:(total_points - test_points)]))
ts_test  <- ts(as.numeric(my_time_series[(total_points - test_points + 1):total_points]), 
               start = (total_points - test_points + 1))

# ---- 5. VISUALIZING TIME SERIES ----

# Plot the whole series WITH FUTURE FORECAST
# First, we need to train a model on the full data and forecast ahead
cat("\n--- Generating Forecast for Visualization ---\n")
temp_model <- auto.arima(my_time_series, lambda = BoxCox.lambda(my_time_series), 
                         biasadj = TRUE, stepwise = FALSE, approximation = FALSE)
temp_forecast <- forecast(temp_model, h = 24)

plot_ts <- autoplot(temp_forecast) + 
  labs(title = "Time Series Data with Forecast",
       x = "Time", y = "Value") + 
  theme_light() +
  theme(panel.border = element_rect(color = "black", fill = NA, linewidth = 1.5),
        panel.grid.major = element_line(color = "gray90", size = 0.2),
        panel.grid.minor = element_blank(),
        plot.background = element_rect(color = "black", fill = "white", linewidth = 1.5),
        plot.margin = margin(1, 1, 1, 1, "cm"))
ggsave("figures/ts_original.png", plot = plot_ts, width = 10, height = 6)

# Decompose: See the Trend, Seasonality, and Noise
# (Only works if we have seasonality, i.e., frequency > 1)
if(frequency(my_time_series) > 1) {
  plot_stl <- autoplot(stl(my_time_series, s.window = "periodic")) + 
    labs(title = "Decomposition (Trend & Seasonality)") +
    theme_minimal() +
    theme(panel.border = element_rect(color = "black", fill = NA, linewidth = 1))
  ggsave("figures/ts_decomposition.png", plot = plot_stl)
}

# ACF Plot: Checks if past values are related to current values
plot_acf <- ggAcf(my_time_series, lag.max = 40) + 
  labs(title = "ACF Plot (Autocorrelation)") + 
  theme_minimal() +
  theme(panel.border = element_rect(color = "black", fill = NA, linewidth = 1))
ggsave("figures/ts_acf.png", plot = plot_acf)

# PACF Plot: Similar to ACF but removes intermediate effects
plot_pacf <- ggPacf(my_time_series, lag.max = 40) + 
  labs(title = "PACF Plot (Partial Autocorrelation)") + 
  theme_minimal() +
  theme(panel.border = element_rect(color = "black", fill = NA, linewidth = 1))
ggsave("figures/ts_pacf.png", plot = plot_pacf)

# Show where we split the data
plot_split <- autoplot(ts_train, series = "Training Data") + 
  autolayer(ts_test, series = "Test Data") + 
  labs(title = "Training vs Test Split",
       x = "Time", y = "Value") + 
  scale_colour_manual(values = c("Training Data" = "blue", "Test Data" = "red")) +
  theme_light() +
  theme(panel.border = element_rect(color = "black", fill = NA, linewidth = 1.5),
        panel.grid.major = element_line(color = "gray90", size = 0.2, linetype = "dashed"),
        panel.grid.minor = element_blank(),
        plot.background = element_rect(color = "black", fill = "white", linewidth = 1.5),
        axis.text = element_text(color = "black"),
        legend.position = "top",
        legend.title = element_blank(),
        plot.title = element_text(size = 14, face = "bold"),
        plot.margin = margin(1, 1, 1, 1, "cm")) +
  scale_x_continuous(breaks = scales::pretty_breaks(n = 4))
ggsave("figures/ts_split.png", plot = plot_split, width = 10, height = 6, dpi = 300)

# ---- 6. BUILDING FORECAST MODELS ----

cat("\n========== TIME SERIES FORECASTING ==========\n")

# Box-Cox Transformation: Makes the variance stable
lambda_val <- BoxCox.lambda(ts_train)
cat("Optimal Box-Cox Lambda:", round(lambda_val, 4), "\n")

# Model 1: ARIMA (Auto Regressive Integrated Moving Average)
# auto.arima() finds the best parameters automatically.
cat("\n--- Fitting ARIMA Model ---\n")
model_arima <- auto.arima(ts_train, lambda = lambda_val, biasadj = TRUE, 
                          stepwise = FALSE, approximation = FALSE)
print(model_arima)

# Model 2: ETS (Error, Trend, Seasonality)
cat("\n--- Fitting ETS Model ---\n")
model_ets <- ets(ts_train, lambda = lambda_val, biasadj = TRUE)
print(model_ets)

# Make Forecasts for the test period
forecast_arima <- forecast(model_arima, h = test_points)
forecast_ets   <- forecast(model_ets, h = test_points)

# ---- 7. PLOTTING FORECASTS ----

# Plot ARIMA Forecast vs Actual
plot_fc_arima <- autoplot(ts_train, series = "Train") + 
  autolayer(ts_test, series = "Actual", color = "red") +
  autolayer(forecast_arima, series = "ARIMA Forecast", PI = FALSE, color = "blue") +
  scale_colour_manual(values = c("Train" = "goldenrod", "Actual" = "red", "ARIMA Forecast" = "blue")) +
  labs(title = "ARIMA Forecast vs Actual Data",
       x = "Time", y = "Value") + 
  theme_light() +
  theme(panel.border = element_rect(color = "black", fill = NA, linewidth = 1.5),
        panel.grid.major = element_line(color = "gray90", size = 0.2, linetype = "dashed"),
        panel.grid.minor = element_blank(),
        plot.background = element_rect(color = "black", fill = "white", linewidth = 1.5),
        axis.text = element_text(color = "black"),
        legend.position = "top",
        legend.title = element_blank(),
        plot.title = element_text(size = 14, face = "bold"),
        plot.margin = margin(1, 1, 1, 1, "cm")) +
  scale_x_continuous(breaks = scales::pretty_breaks(n = 5))
ggsave("figures/ts_forecast_arima.png", plot = plot_fc_arima, width = 10, height = 6, dpi = 300)

# Plot ETS Forecast vs Actual
plot_fc_ets <- autoplot(ts_train, series = "Train") + 
  autolayer(ts_test, series = "Actual", color = "red") +
  autolayer(forecast_ets, series = "ETS Forecast", PI = FALSE, color = "darkgreen") +
  scale_colour_manual(values = c("Train" = "goldenrod", "Actual" = "red", "ETS Forecast" = "forestgreen")) +
  labs(title = "ETS Forecast vs Actual Data",
       x = "Time", y = "Value") + 
  theme_light() +
  theme(panel.border = element_rect(color = "black", fill = NA, linewidth = 1.5),
        panel.grid.major = element_line(color = "gray90", size = 0.2, linetype = "dashed"),
        panel.grid.minor = element_blank(),
        plot.background = element_rect(color = "black", fill = "white", linewidth = 1.5),
        axis.text = element_text(color = "black"),
        legend.position = "top",
        legend.title = element_blank(),
        plot.title = element_text(size = 14, face = "bold"),
        plot.margin = margin(1, 1, 1, 1, "cm")) +
  scale_x_continuous(breaks = scales::pretty_breaks(n = 5))
ggsave("figures/ts_forecast_ets.png", plot = plot_fc_ets, width = 10, height = 6, dpi = 300)

# ---- 8. CHECKING RESIDUALS (Diagnostics) ----

# We want residuals to look like white noise (random).

# Check ARIMA
png("figures/ts_resid_arima.png", width = 1200, height = 900, res = 150)
par(mar = c(5, 4, 4, 2) + 0.1)
checkresiduals(model_arima)
dev.off()

# Check ETS
png("figures/ts_resid_ets.png", width = 1200, height = 900, res = 150)
par(mar = c(5, 4, 4, 2) + 0.1)
checkresiduals(model_ets)
dev.off()

# ---- 9. COMPARING ACCURACY ----

cat("\n========== COMPARING FORECAST ACCURACY ==========\n")

# We also check simple "Naive" models to see if our complex models are actually better.
# Naive Model: Tomorrow will be the same as today.
# Seasonal Naive: Next January will be the same as last January.

model_naive  <- naive(ts_train, h = test_points)
model_snaive <- snaive(ts_train, h = test_points)

# Calculate accuracy for all 4 models
acc_naive  <- accuracy(model_naive, ts_test)
acc_snaive <- accuracy(model_snaive, ts_test)
acc_arima  <- accuracy(forecast_arima, ts_test)
acc_ets    <- accuracy(forecast_ets, ts_test)

# Put it all in a table
accuracy_table <- data.frame(
  Model = c("Naive", "Seasonal Naive", "ARIMA", "ETS"),
  RMSE = c(acc_naive[2,"RMSE"], acc_snaive[2,"RMSE"], 
           acc_arima[2,"RMSE"], acc_ets[2,"RMSE"]),
  MAE = c(acc_naive[2,"MAE"], acc_snaive[2,"MAE"], 
          acc_arima[2,"MAE"], acc_ets[2,"MAE"]),
  MAPE = c(acc_naive[2,"MAPE"], acc_snaive[2,"MAPE"], 
           acc_arima[2,"MAPE"], acc_ets[2,"MAPE"])
)

cat("\n--- Accuracy Metrics (Lower is Better) ---\n")
print(accuracy_table)

# Plot the RMSE to see which bar is smallest
plot_acc <- ggplot(accuracy_table, aes(x = reorder(Model, RMSE), y = RMSE, fill = Model)) +
  geom_col() + 
  geom_text(aes(label = round(RMSE, 2)), vjust = -0.5) +
  labs(title = "Model Accuracy Comparison (RMSE)", subtitle = "Lower bar is better") + 
  theme_minimal() +
  theme(panel.border = element_rect(color = "black", fill = NA, linewidth = 1))
ggsave("figures/ts_accuracy_comparison.png", plot = plot_acc)

# ---- 10. FORECASTING THE FUTURE ----

cat("\n========== FORECASTING INTO THE FUTURE ==========\n")

# Now we train a model on the FULL dataset to predict what comes next.
# This is different from the test/train split above, which was just for validation.

# Fit ARIMA on the entire time series
cat("\n--- Training ARIMA on Full Data ---\n")
final_model <- auto.arima(my_time_series, lambda = lambda_val, biasadj = TRUE, 
                          stepwise = FALSE, approximation = FALSE)
print(final_model)

# Forecast the next 24 months into the future
future_periods <- 24
cat("\nForecasting the next", future_periods, "months...\n")
future_forecast <- forecast(final_model, h = future_periods)

# Print future forecast results
print(future_forecast)

# Plot the forecast
plot_future <- autoplot(future_forecast) + 
  labs(title = "Time Series Forecast (Future Prediction)",
       subtitle = "Blue line shows the forecast with confidence bands",
       x = "Time", y = "Value") + 
  theme_light() +
  theme(panel.border = element_rect(color = "black", fill = NA, linewidth = 1.5),
        panel.grid.major = element_line(color = "gray90", size = 0.2),
        panel.grid.minor = element_blank(),
        plot.background = element_rect(color = "black", fill = "white", linewidth = 1.5),
        axis.text = element_text(color = "black"),
        plot.title = element_text(size = 14, face = "bold"),
        plot.margin = margin(1, 1, 1, 1, "cm")) +
  scale_x_continuous(breaks = scales::pretty_breaks(n = 5))
ggsave("figures/ts_forecast_future.png", plot = plot_future, width = 10, height = 6, dpi = 300)

cat("\nFuture forecast plot saved to 'figures/ts_forecast_future.png'\n")

# ============================================================
# FINAL SUMMARY
# ============================================================

cat("\n")
cat("============================================================\n")
cat("           PROJECT SUMMARY & RESULTS                        \n")
cat("============================================================\n")

cat("\n--- Best MLR Model ---\n")
if(rmse_full < rmse_reduced) {
  cat("The Full Model (with x3) was better.\n")
  cat("RMSE:", round(rmse_full, 4), "\n")
} else {
  cat("The Reduced Model (without x3) was better.\n")
  cat("RMSE:", round(rmse_reduced, 4), "\n")
}

cat("\n--- Best Time Series Model ---\n")
best_model_index <- which.min(accuracy_table$RMSE)
best_model_name <- accuracy_table$Model[best_model_index]
best_model_rmse <- accuracy_table$RMSE[best_model_index]

cat("The best model was:", best_model_name, "\n")
cat("RMSE:", round(best_model_rmse, 4), "\n")

cat("\nAll figures have been saved to the 'figures' folder.\n")
cat("Analysis Complete.\n")

