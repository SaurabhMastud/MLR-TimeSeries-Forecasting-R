# Load packages
library(tidyverse)
library(caret)
library(pROC)

# Load data
cancer_data <- read.csv("data/Cancerdata.csv")


# QUESTION 2: Exploration Analysis of Data
# Basic info
cat("Dimensions:", nrow(cancer_data), "rows x", ncol(cancer_data), "columns\n")
cat("Missing values:", sum(is.na(cancer_data)), "\n\n")

# Class distribution
benign <- sum(cancer_data$target == 0)
malignant <- sum(cancer_data$target == 1)
total <- nrow(cancer_data)

cat("Class Distribution:\n")
cat("Benign (0):", benign, "(", round(benign/total*100, 2), "%)\n")
cat("Malignant (1):", malignant, "(", round(malignant/total*100, 2), "%)\n")
cat("Imbalance Ratio:", round(benign/malignant, 2), ":1\n\n")
cat("ANSWER: Yes, moderate class imbalance exists (62.7% vs 37.3%)\n\n")


# QUESTION 3: compute the estimated model equation

# Convert target to factor
cancer_data$target <- as.factor(cancer_data$target)
 
# a. Split data (70-30)
set.seed(123)
train_index <- createDataPartition(cancer_data$target, p = 0.7, list = FALSE)
train_data <- cancer_data[train_index, ]
test_data <- cancer_data[-train_index, ]

cat("Training set:", nrow(train_data), "observations\n")
cat("Testing set:", nrow(test_data), "observations\n\n")
# Train model
logistic_model <- glm(target ~ ., data = train_data, family = binomial)

# Predictions
test_probs <- predict(logistic_model, newdata = test_data, type = "response")
test_preds <- as.factor(ifelse(test_probs > 0.5, 1, 0))

# b. Evaluation
conf_matrix <- confusionMatrix(test_preds, test_data$target, positive = "1")
roc_result <- roc(test_data$target, test_probs)
auc_value <- auc(roc_result)

# c. below is the interpretention of model
cat("EVALUATION METRICS:\n")
cat("Accuracy:", round(conf_matrix$overall['Accuracy']*100, 2), "%\n")
cat("Sensitivity:", round(conf_matrix$byClass['Sensitivity']*100, 2), "%\n")
cat("Specificity:", round(conf_matrix$byClass['Specificity']*100, 2), "%\n")
cat("Precision:", round(conf_matrix$byClass['Precision']*100, 2), "%\n")
cat("F1-Score:", round(conf_matrix$byClass['F1']*100, 2), "%\n")
cat("AUC:", round(auc_value, 4), "\n\n")
cat("Confusion Matrix:\n")
print(conf_matrix$table)
cat("\n")

# QUESTION 4: Test Significance using α = 0.05

coef_summary <- summary(logistic_model)$coefficients
p_values <- coef_summary[-1, 4]
alpha <- 0.05

significant_vars <- names(p_values[p_values < alpha])
non_significant_vars <- names(p_values[p_values >= alpha])

cat("Significance level (α):", alpha, "\n")
cat("Total variables:", length(p_values), "\n")
cat("Significant (p < 0.05):", length(significant_vars), "\n")
cat("Non-significant (p ≥ 0.05):", length(non_significant_vars), "\n\n")

cat("SIGNIFICANT VARIABLES:\n")
for(i in 1:length(significant_vars)) {
  cat(i, ". ", significant_vars[i], " (p = ", 
      format(p_values[significant_vars[i]], scientific = TRUE, digits = 3), ")\n", sep = "") 
}
cat("\n")

cat("NON-SIGNIFICANT VARIABLES:\n") 
for(i in 1:length(non_significant_vars)) {
  cat(i, ". ", non_significant_vars[i], " (p = ", 
      round(p_values[non_significant_vars[i]], 4), ")\n", sep = "")
}
cat("\n")

# QUESTION 5: Odds Ratios for 5 Variables

coefficients <- coef(logistic_model)[-1]
odds_ratios <- exp(coefficients)

selected_vars <- c("worst.perimeter", "worst.concave.points", 
                   "mean.texture", "mean.smoothness", "worst.symmetry")

for(i in 1:length(selected_vars)) {
  var <- selected_vars[i]
  coef_val <- coefficients[var]
  or_val <- odds_ratios[var]
  p_val <- coef_summary[var, 4]
  
  cat(i, ". ", toupper(var), "\n", sep = "")
  cat("   Coefficient: ", round(coef_val, 4), "\n", sep = "")
  cat("   Odds Ratio: ", round(or_val, 4), "\n", sep = "")
  cat("   P-value: ", format(p_val, scientific = TRUE, digits = 3), "\n", sep = "")
  
  if(or_val > 1) {
    cat("   Interpretation: ", round((or_val-1)*100, 1), "% increase in odds per unit increase\n", sep = "")
  } else {
    cat("   Interpretation: ", round((1-or_val)*100, 1), "% decrease in odds per unit increase\n", sep = "")
  }
  cat("\n")
}

# QUESTION 6: predict whether the patient tumour is likely to be malignant or benign


cat("Patient Data:\n")
cat("Mean radius = 14.5\n")
cat("Mean texture = 18.0\n")
cat("Mean smoothness = 0.095\n")
cat("Mean symmetry = 0.180\n\n")

# Prepare patient data
patient_data <- data.frame(t(colMeans(train_data[, -which(names(train_data) == "target")])))
patient_data$mean_radius <- 14.5
patient_data$mean_texture <- 18.0
patient_data$mean_smoothness <- 0.095
patient_data$mean_symmetry <- 0.180

# Predict
patient_prob <- predict(logistic_model, newdata = patient_data, type = "response")
patient_class <- ifelse(patient_prob > 0.5, 1, 0)
patient_label <- ifelse(patient_class == 1, "MALIGNANT", "BENIGN")

cat("PREDICTION RESULTS:\n")
cat("Probability of Malignant:", round(patient_prob, 4), "(", round(patient_prob*100, 2), "%)\n")
cat("Probability of Benign:", round(1-patient_prob, 4), "(", round((1-patient_prob)*100, 2), "%)\n")
cat("Predicted Class:", patient_label, "\n\n")
cat("Model Accuracy:", round(conf_matrix$overall['Accuracy']*100, 1), "%\n")
cat("AUC:", round(auc_value, 4), "\n")
cat("Significant Variables:", length(significant_vars), "/", length(p_values), "\n")
cat("Patient Prediction:", patient_label, "\n")
    