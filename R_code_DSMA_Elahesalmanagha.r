# install.packages(c("tidyverse", "lubridate", "riem", "caret", "kernlab", "rpart", "randomForest", 
                      "xgboost", "e1071", "class", "nnet", "pROC", "gbm", "rpart.plot", 
                      "corrplot", "ipred", "mice", "gridExtra", "gender"))

library(tidyverse)
library(lubridate)
library(riem)
library(caret)
library(kernlab)
library(rpart)
library(randomForest)
library(xgboost)
library(pROC)
library(gbm)
library(rpart.plot)
library(corrplot)
library(ipred) 
library(mice) 
library(dplyr)
library(tidyr)

# --- 1. LOAD DATA & JOIN EXTERNAL SOURCES ---

df <- read_csv("test4.csv")

# Ensure Date format
df <- df %>%
  mutate(
    date_key = as.Date(join_date_key), 
    review_year = year(date_key)
  )

# -------------------------------------------------------------------------

# --- DOWNLOADING & JOINING WEATHER DATA VIA RIEM ---

start_date <- min(df$date_key)
end_date <- max(df$date_key)

weather_raw <- riem_measures(station = "MSY", date_start = start_date, date_end = end_date)

daily_weather <- weather_raw %>%
  mutate(date_key = as.Date(valid)) %>%
  group_by(date_key) %>%
  summarise(
    avg_temp_f = mean(tmpf, na.rm = TRUE),
    total_precip_in = sum(p01i, na.rm = TRUE),
    did_rain_snow = ifelse(sum(p01i, na.rm = TRUE) > 0.05, 1, 0)
  )

final_df <- df %>%
  left_join(daily_weather, by = "date_key") %>%
  mutate(
    did_rain_snow = replace_na(did_rain_snow, 0),
    avg_temp_f = replace_na(avg_temp_f, mean(avg_temp_f, na.rm = TRUE))
  )

# --- B. GENDER PREDICTION (Predict & Join) ---

# install.packages("gender")

library(gender)

unique_names <- unique(na.omit(final_df$user_first_name))
gender_results <- gender(unique_names, method = "ssa", years = c(1932, 2012)) %>%
  select(name, gender) %>% distinct()

final_df <- final_df %>%
  left_join(gender_results, by = c("user_first_name" = "name")) %>%
  mutate(
    is_female = ifelse(gender == "female", 1, 0),
    is_male = ifelse(gender == "male", 1, 0),
    is_female = replace_na(is_female, 0),
    is_male = replace_na(is_male, 0)
  )

# --- 2. FEATURE ENGINEERING ---

ml_data <- final_df %>%
  mutate(
    # 1. Target Variable
    satisfaction = factor(ifelse(satisfaction_binary == 1, "Yes", "No"), levels = c("Yes", "No")),
    
    # 2. Fix Price Range (Handle NULL/NA values from SQL)
    price_range = as.numeric(ifelse(is.na(price_range), 2, price_range)),
    
    # New Features
    is_peak_hour = factor(ifelse(hour_of_day %in% c(12, 13, 18, 19, 20), 1, 0)),
    is_pleasant_weather = factor(ifelse(avg_temp_f >= 60 & avg_temp_f <= 80 & did_rain_snow == 0, 1, 0)),
    
    # Factorize binary/categorical columns for ML
    is_weekend_review = factor(is_weekend_review),
    category_asian = factor(category_asian),
    category_american = factor(category_american),
    category_mexican = factor(category_mexican),
    category_others = factor(category_others),
    has_wifi = factor(has_wifi),
    has_outdoor_seating = factor(has_outdoor_seating),
    takes_reservations = factor(takes_reservations),
    serves_alcohol = factor(serves_alcohol),
    good_for_kids = factor(good_for_kids),
    open_on_weekends = factor(open_on_weekends),
    ambience_romantic = factor(ambience_romantic),
    ambience_classy = factor(ambience_classy),
    ambience_hipster = factor(ambience_hipster),
    ambience_touristy = factor(ambience_touristy),
    ambience_trendy = factor(ambience_trendy),
    ambience_casual = factor(ambience_casual),
    user_is_elite = factor(user_is_elite),
    is_female = factor(is_female),
    is_male = factor(is_male),
    stars_above_zip_median = factor(stars_above_zip_median),
    zip_code_above_avg_reviews = factor(zip_code_above_avg_reviews),
    persona_tough_critic = factor(persona_tough_critic),
    persona_optimist = factor(persona_optimist)
  ) %>%
  select(
    satisfaction,
    is_peak_hour, 
    is_pleasant_weather,
    category_asian, category_american, category_mexican, category_others,
    has_wifi, has_outdoor_seating, takes_reservations, serves_alcohol, 
    price_range, good_for_kids, open_on_weekends,
    ambience_romantic, ambience_classy, ambience_hipster, 
    ambience_touristy, ambience_trendy, ambience_casual,
    avg_temp_f, did_rain_snow, is_weekend_review,
    
    # --- UPDATED USER BEHAVIOR FEATURES ---
    review_text_length,
    user_tenure_days_at_review,
    user_rating_volatility,
    pct_5_star_reviews,
    pct_1_star_reviews,
    user_stringency_gap,
    persona_tough_critic,
    persona_optimist,
    user_useful_ratio,
    user_funny_ratio,
    user_cool_ratio,
    user_total_engagement_ratio,
    user_is_elite, user_fan_count, user_friend_count, is_female, is_male,
    
    # --- COMPARATIVE & DERIVED FEATURES ---
    stars_above_zip_median, zip_code_above_avg_reviews,
    count_photos_total, count_photos_food,  
    count_photos_ambience, count_checkins_total
  )

# --- 2b. REPLACE MISSING VALUES VIA MICE IMPUTATION ---

sum(is.na(ml_data))

# method = 'cart' is robust for mixed data (factors + numeric)
# m = 1 (Single imputation) is sufficient for ML training and faster
imputed_object <- mice(ml_data, m=1, method='cart', maxit=5, seed=500, print=FALSE)

# Replace ml_data with the completed (imputed) version
ml_data <- complete(imputed_object)

glimpse(ml_data)

# ---------------------------------------------------

summary(ml_data)

# 1. Prepare data
desc_data <- ml_data %>%
  mutate(across(where(is.factor), ~ as.numeric(as.factor(.)) - 1))

# 2. Define the full list of stats
# N = Count of non-missing values
stats_list <- list(
  N      = ~sum(!is.na(.x)),
  Mean   = ~mean(.x, na.rm = TRUE),
  SD     = ~sd(.x, na.rm = TRUE),
  Min    = ~min(.x, na.rm = TRUE),
  Median = ~median(.x, na.rm = TRUE),
  Max    = ~max(.x, na.rm = TRUE)
)

# 3. Calculate and Pivot
table_4_full <- desc_data %>%
  summarise(across(everything(), stats_list)) %>%
  pivot_longer(everything(), 
               names_to = c("Variable", ".value"), 
               names_pattern = "(.*)_(N|Mean|SD|Min|Median|Max)")

# 4. Final Formatting (Rounding)
table_4_final <- table_4_full %>%
  mutate(N = as.integer(N)) %>% # N should be a whole number
  mutate(across(c(Mean, SD, Min, Median, Max), ~ round(., 3)))

# 5. Print it
print("--- TABLE 4: N, MEAN, SD, MIN, MEDIAN, MAX ---")
print(as.data.frame(table_4_final))

# --- 3. SIGNIFICANCE TESTING / FEATURE SELECTION ---

# A. Remove Zero Variance (Constants)
nzv <- nearZeroVar(ml_data)
if(length(nzv) > 0) {
  ml_data <- ml_data[, -nzv]
}

# B. Remove Highly Correlated Variables
numeric_cols <- ml_data %>% select(where(is.numeric))
cor_matrix <- cor(numeric_cols)
high_corr_indices <- findCorrelation(cor_matrix, cutoff = 0.85)

if(length(high_corr_indices) > 0) {
  dropped_vars <- names(numeric_cols)[high_corr_indices]
  print("Dropping highly correlated variables:")
  print(dropped_vars)
  ml_data <- ml_data %>% select(-all_of(dropped_vars))
}

# --- 4. SPLIT DATA ---
set.seed(123)
trainIndex <- createDataPartition(ml_data$satisfaction, p = .75, list = FALSE)
trainData <- ml_data[ trainIndex,]
testData  <- ml_data[-trainIndex,]

fitControl <- trainControl(method = "cv", number = 5, classProbs = TRUE, 
                           summaryFunction = twoClassSummary, sampling = "down")

table(trainData$satisfaction)

fitControl_smote <- trainControl(method = "cv", number = 5, classProbs = TRUE,
                                 summaryFunction = twoClassSummary, sampling = "smote"
)

# --- PREVIEW FUNCTION ---
preview_model <- function(trained_model, test_data, title_text) {
  probs <- predict(trained_model, test_data, type = "prob")[, "Yes"]
  preds <- predict(trained_model, test_data)
  
  roc_obj <- roc(response = test_data$satisfaction, predictor = probs, levels = c("No", "Yes"), quiet = TRUE)
  cm <- confusionMatrix(preds, test_data$satisfaction)
  
  lift_df <- data.frame(actual = ifelse(test_data$satisfaction == "Yes", 1, 0), prob = probs) %>% arrange(desc(prob))
  n_top <- floor(0.1 * nrow(lift_df))
  tdl_val <- ifelse(mean(lift_df$actual) > 0, mean(lift_df[1:n_top, "actual"]) / mean(lift_df$actual), 0)
  
  cat("\n---", title_text, "---\n")
  cat("Accuracy:", round(cm$overall["Accuracy"], 4), "\n")
  cat("AUC:     ", round(auc(roc_obj), 4), "\n")
  cat("GINI:    ", round((2 * auc(roc_obj)) - 1, 4), "\n")
  cat("TDL:     ", round(tdl_val, 4), "\n")
  cat("Confusion Matrix:\n")
  print(cm$table)
  
  plot(roc_obj, print.auc = TRUE, main = paste("ROC:", title_text), col = "blue")
}


# --- X --- FINE TUNING --- X ---

# 1. Extract P-values from the initial GLM model
model_glm <- train(satisfaction ~ ., data = trainData, method = "glm", metric = "ROC", 
                   trControl = fitControl, preProcess = c("center", "scale"))
preview_model(model_glm, testData, "Logistic Regression")

summary(model_glm$finalModel)

glm_summary <- summary(model_glm$finalModel)
coef_table <- glm_summary$coefficients

# 2. Identify Insignificant Variables (P-value > 0.05)
insig_indices <- which(coef_table[, 4] > 0.05)
insig_names_raw <- rownames(coef_table)[insig_indices]

# 3. Clean up variable names
clean_names <- gsub("1$", "", insig_names_raw)   # Remove '1' from binary factors
clean_names <- gsub("Yes$", "", clean_names)     # Remove 'Yes' suffix if present
clean_names <- unique(clean_names)               # Remove duplicates

# Filter to ensure we only remove columns that actually exist in our data
vars_to_remove <- intersect(clean_names, colnames(ml_data))
vars_to_remove <- vars_to_remove[vars_to_remove != "(Intercept)"]

if(length(vars_to_remove) > 0) {
  message(paste("Detected", length(vars_to_remove), "insignificant variables:"))
  print(vars_to_remove)
  
  # 4. Remove these variables from ml_data
  message("Removing variables and re-splitting data...")
  ml_data_tuned <- ml_data %>% select(-all_of(vars_to_remove))
  
  # 5. Re-Split the Data
  set.seed(123)
  trainIndex <- createDataPartition(ml_data_tuned$satisfaction, p = .75, list = FALSE)
  trainData <- ml_data_tuned[trainIndex,]
  testData  <- ml_data_tuned[-trainIndex,]
  
  # 6. Re-Train Logistic Regression on Tuned Data
  message("Re-training Logistic Regression (Tuned)...")
  model_glm_tuned <- train(satisfaction ~ ., data = trainData, 
                           method = "glm", metric = "ROC", 
                           trControl = fitControl, preProcess = c("center", "scale"))
  
  # Preview the new model
  preview_model(model_glm_tuned, testData, "Logistic Regression (Tuned)")
  
  # REPLACE the old model object so it's used in the final table
  model_glm <- model_glm_tuned
  
} else {
  message("All variables are significant! No fine-tuning needed.")
}

summary(model_glm)

# --- 5. TRAIN 9 MODELS ---

# 1. Logistic Regression

ptm <- proc.time()
model_glm <- train(satisfaction ~ ., 
                   data = trainData, 
                   method = "glm", 
                   metric = "ROC", 
                   trControl = fitControl)
time_taken1ut <- proc.time() - ptm
print(time_taken1ut)

preview_model(model_glm, testData, "Logistic Regression")

# 2. Decision Tree

ptm <- proc.time()
model_tree <- train(satisfaction ~ ., 
                    data = trainData, 
                    method = "rpart", 
                    metric = "ROC", 
                    trControl = fitControl, 
                    preProcess = c("center", "scale"))
time_taken2ut <- proc.time() - ptm
print(time_taken2ut)

preview_model(model_tree, testData, "Decision Tree")

library(rpart.plot)

rpart.plot(model_tree$finalModel, 
           type = 2, 
           extra = 106, 
           under = TRUE, 
           faclen = 0, 
           box.palette = "GnBu", 
           main = "Decision Tree Rules for Customer Satisfaction")

# 3. Random Forest

ptm <- proc.time()
model_rf <- train(satisfaction ~ ., 
                  data = trainData, 
                  method = "rf", 
                  metric = "ROC", 
                  trControl = fitControl, 
                  ntree = 100, 
                  preProcess = c("center", "scale"))
time_taken3ut <- proc.time() - ptm
print(time_taken3ut)

preview_model(model_rf, testData, "Random Forest")

# 4. GBM

ptm <- proc.time()
model_gbm <- train(satisfaction ~ ., 
                   data = trainData, 
                   method = "gbm", 
                   metric = "ROC", 
                   trControl = fitControl, 
                   verbose = FALSE, 
                   preProcess = c("center", "scale"))
time_taken4ut <- proc.time() - ptm
print(time_taken4ut)

preview_model(model_gbm, testData, "Gradient Boosting")

# 5. KNN

ptm <- proc.time()
model_knn <- train(satisfaction ~ ., 
                   data = trainData, 
                   method = "knn", 
                   metric = "ROC", 
                   trControl = fitControl, 
                   preProcess = c("center", "scale"))
time_taken5ut <- proc.time() - ptm
print(time_taken5ut)

preview_model(model_knn, testData, "KNN")

# 6. Naive Bayes

ptm <- proc.time()
model_nb <- train(satisfaction ~ ., 
                  data = trainData, 
                  method = "nb", 
                  metric = "ROC", 
                  trControl = fitControl, 
                  preProcess = c("center", "scale"))
time_taken6ut <- proc.time() - ptm
print(time_taken6ut)

preview_model(model_nb, testData, "Naive Bayes")

# 7. SVM

set.seed(123)
svm_train_index <- createDataPartition(trainData$satisfaction, p = 0.10, list = FALSE)
trainData_svm <- trainData[svm_train_index, ]

ptm <- proc.time()
model_svm <- train(satisfaction ~ ., 
                   data = trainData_svm, 
                   method = "svmRadial", 
                   metric = "ROC", 
                   trControl = fitControl, 
                   preProcess = c("center", "scale"))
time_taken7ut <- proc.time() - ptm
print(time_taken7ut)

preview_model(model_svm, testData, "SVM")

# 8. Neural Network

ptm <- proc.time()
model_nnet <- train(satisfaction ~ ., 
                    data = trainData, 
                    method = "nnet", 
                    metric = "ROC", 
                    trControl = fitControl, 
                    trace = FALSE, 
                    preProcess = c("center", "scale"))
time_taken8ut <- proc.time() - ptm
print(time_taken8ut)

preview_model(model_nnet, testData, "Neural Network")

# 9. Bagging

ptm <- proc.time()
model_bag <- train(satisfaction ~ ., 
                   data = trainData, 
                   method = "treebag", 
                   trControl = fitControl, 
                   nbagg = 50, 
                   control = rpart.control(minsplit = 2, cp = 0))
time_taken9ut <- proc.time() - ptm
print(time_taken9ut)

preview_model(model_bag, testData, "Bagged Tree")

# --- 6. FINAL SUMMARY ---
calc_metrics_final <- function(model, test_data, model_name) {
  probs <- predict(model, test_data, type = "prob")[, "Yes"]
  preds <- predict(model, test_data)
  
  roc_obj <- roc(response = test_data$satisfaction, predictor = probs, levels = c("No", "Yes"), quiet = TRUE)
  
  cm <- confusionMatrix(preds, test_data$satisfaction, mode = "everything", positive = "Yes")
  
  lift_df <- data.frame(actual = ifelse(test_data$satisfaction == "Yes", 1, 0), prob = probs) %>% arrange(desc(prob))
  n_top <- floor(0.1 * nrow(lift_df))
  tdl_val <- ifelse(mean(lift_df$actual) > 0, mean(lift_df[1:n_top, "actual"]) / mean(lift_df$actual), 0)
  
  return(data.frame(
    Model = model_name, 
    Accuracy = cm$overall["Accuracy"], 
    AUC = auc(roc_obj), 
    GINI = (2*auc(roc_obj))-1, 
    TDL = tdl_val,
    Precision = cm$byClass["Precision"],
    Recall = cm$byClass["Recall"],
    F1 = cm$byClass["F1"]
  ))
}

final_results_ut <- rbind(
  calc_metrics_final(model_glm, testData, "Logistic Regression"),
  calc_metrics_final(model_tree, testData, "Decision Tree"),
  calc_metrics_final(model_rf, testData, "Random Forest"),
  calc_metrics_final(model_gbm, testData, "Gradient Boosting"),
  calc_metrics_final(model_knn, testData, "KNN"),
  calc_metrics_final(model_nb, testData, "Naive Bayes"),
  calc_metrics_final(model_svm, testData, "SVM"),
  calc_metrics_final(model_nnet, testData, "Neural Network"),
  calc_metrics_final(model_bag, testData, "Bagging")
)

print(final_results_ut %>% arrange(desc(GINI)))

# --- MODEL COMPARISON VISUALIZATION ---
library(ggplot2)
library(gridExtra)
library(reshape2)

# 1. Prepare the Data

# --- VISUALIZATION: COMPARISON CHART ---

plot_data <- final_results_ut %>%
  select(Model, GINI, TDL) %>%
  melt(id.vars = "Model", variable.name = "Metric", value.name = "Score")

# Calculate scaling factor to make TDL fit on the same graph as GINI
# GINI is ~0.6, TDL is ~1.4. Ratio is approx 2.5
scale_factor <- max(final_results_ut$TDL) / max(final_results_ut$GINI)

p1 <- ggplot(final_results_ut, aes(x = reorder(Model, GINI))) +
  # GINI Bars (Left Axis)
  geom_col(aes(y = GINI, fill = "GINI"), width = 0.5, position = position_dodge(width = 0.6)) +
  
  # TDL Bars (Right Axis - Scaled Down)
  geom_col(aes(y = TDL / scale_factor, fill = "TDL"), width = 0.5, position = position_nudge(x = 0.2)) +
  
  # Secondary Axis Setup
  scale_y_continuous(
    name = "GINI Coefficient",
    sec.axis = sec_axis(~ . * scale_factor, name = "Top Decile Lift (TDL)")
  ) +
  
  # Labels and Colors
  labs(title = "Model Comparison: GINI vs TDL (Dual Axis Bars)", x = "Model") +
  theme_minimal() +
  scale_fill_manual(values = c("GINI" = "steelblue", "TDL" = "grey")) +
  theme(
    axis.text.x = element_text(angle = 45, hjust = 1),
    legend.position = "bottom",
    legend.title = element_blank()
  ) +
  
  # Add Accuracy Text
  geom_text(aes(y = 0.65, label = paste0("Acc:\n", round(Accuracy * 100, 1), "%")), 
            vjust = 0, color = "black", size = 3, fontface = "bold")

print(p1)

# -------------------------------------------------------------------------

# --- HYPERTUNED MODELS ---

# 1. Logistic Regression (Elastic Net)
# Tuning alpha (0=Ridge, 1=Lasso) and lambda (penalty)
glmGrid <- expand.grid(alpha = seq(0, 1, by = 0.2), 
                       lambda = c(0.001, 0.01, 0.1))

ptm <- proc.time()
model_glm_tuned <- train(satisfaction ~ ., data = trainData, method = "glmnet", 
                         metric = "ROC", trControl = fitControl, tuneGrid = glmGrid,
                         preProcess = c("center", "scale"))
time_taken1t <- proc.time() - ptm
print(time_taken1t)

preview_model(model_glm_tuned, testData, "Logistic Regression - Tuned")

model_glm_tuned$bestTune

# 2. Decision Tree
# Tuning Complexity Parameter (cp) - smaller = deeper tree
dtGrid <- expand.grid(cp = seq(0.001, 0.05, by = 0.005))

ptm <- proc.time()
model_tree_tuned <- train(satisfaction ~ ., data = trainData, method = "rpart", 
                          metric = "ROC", trControl = fitControl, tuneGrid = dtGrid,
                          preProcess = c("center", "scale"))
time_taken2t <- proc.time() - ptm
print(time_taken2t)

preview_model(model_tree_tuned, testData, "Decision Tree - Tuned")

model_tree_tuned$bestTune

# 3. Random Forest
# Tuning mtry (number of variables per split)
rfGrid <- expand.grid(mtry = c(2, 4, 8, 16))

ptm <- proc.time()
model_rf_tuned <- train(satisfaction ~ ., data = trainData, method = "rf", 
                        metric = "ROC", trControl = fitControl, ntree = 100, 
                        tuneGrid = rfGrid, preProcess = c("center", "scale"))
time_taken3t <- proc.time() - ptm
print(time_taken3t)

preview_model(model_rf_tuned, testData, "Random Forest - Tuned")

model_rf_tuned$bestTune

# 4. GBM (Gradient Boosting)
# Tuning depth, trees, and learning rate (shrinkage)
gbmGrid <- expand.grid(interaction.depth = c(1, 3, 5), 
                       n.trees = c(50, 100, 150), 
                       shrinkage = c(0.1, 0.01),
                       n.minobsinnode = 10)

ptm <- proc.time()
model_gbm_tuned <- train(satisfaction ~ ., data = trainData, method = "gbm", 
                         metric = "ROC", trControl = fitControl, verbose = FALSE, 
                         tuneGrid = gbmGrid, preProcess = c("center", "scale"))
time_taken4t <- proc.time() - ptm
print(time_taken4t)

preview_model(model_gbm_tuned, testData, "Gradient Boosting - Tuned")

model_gbm_tuned$bestTune

# 5. KNN
# Tuning k (number of neighbors)
knnGrid <- expand.grid(k = seq(1, 51, by = 4))

ptm <- proc.time()
model_knn_tuned <- train(satisfaction ~ ., data = trainData, method = "knn", 
                         metric = "ROC", trControl = fitControl, tuneGrid = knnGrid,
                         preProcess = c("center", "scale"))
time_taken5t <- proc.time() - ptm
print(time_taken5t)

preview_model(model_knn_tuned, testData, "KNN - Tuned")

model_knn_tuned$bestTune

# 6. Naive Bayes
# Tuning Laplace smoothing and Kernel density
nbGrid <- expand.grid(fL = c(0, 1, 5), 
                      usekernel = c(TRUE, FALSE), 
                      adjust = 1)

ptm <- proc.time()
model_nb_tuned <- train(satisfaction ~ ., data = trainData, method = "nb", 
                        metric = "ROC", trControl = fitControl, tuneGrid = nbGrid,
                        preProcess = c("center", "scale"))
time_taken6t <- proc.time() - ptm
print(time_taken6t)

preview_model(model_nb_tuned, testData, "Naive Bayes - Tuned")

model_nb_tuned$bestTune

# 7. SVM (Radial)
# Tuning C (Cost) and Sigma (influence)
svmGrid <- expand.grid(sigma = c(0.01, 0.05, 0.1), 
                       C = c(0.25, 0.5, 1, 2))

ptm <- proc.time()
model_svm_tuned <- train(satisfaction ~ ., data = trainData_svm, method = "svmRadial", 
                         metric = "ROC", trControl = fitControl, tuneGrid = svmGrid,
                         preProcess = c("center", "scale"))
time_taken7t <- proc.time() - ptm
print(time_taken7t)

preview_model(model_svm_tuned, testData, "SVM - Tuned")

model_svm_tuned$bestTune

# 8. Neural Network
# Tuning size (hidden units) and decay (weight penalty)
nnGrid <- expand.grid(size = c(1, 5, 10), 
                      decay = c(0.1, 0.01, 0.001))

ptm <- proc.time()
model_nnet_tuned <- train(satisfaction ~ ., 
                          data = trainData, 
                          method = "nnet", 
                          metric = "ROC",
                          trControl = fitControl, 
                          trace = FALSE, 
                          tuneGrid = nnGrid, 
                          preProcess = c("center", "scale"))
time_taken8t <- proc.time() - ptm
print(time_taken8t)

preview_model(model_nnet_tuned, testData, "Neural Network - Tuned")

model_nnet_tuned$bestTune

# 9. Bagging
# Bagging doesn't use a tuneGrid in caret, but we can tune nbagg manually

ptm <- proc.time()
model_bag_tuned <- train(satisfaction ~ ., 
                         data = trainData, 
                         method = "treebag", 
                         trControl = fitControl, 
                         nbagg = 100, 
                         control = rpart.control(minsplit = 2, cp = 0))
time_taken9t <- proc.time() - ptm
print(time_taken9t)

preview_model(model_bag_tuned, testData, "Bagging - Tuned")

model_bag_tuned$bestTune

# --- 6. FINAL SUMMARY ---
calc_metrics_final <- function(model, test_data, model_name) {
  probs <- predict(model, test_data, type = "prob")[, "Yes"]
  preds <- predict(model, test_data)
  
  roc_obj <- roc(response = test_data$satisfaction, predictor = probs, levels = c("No", "Yes"), quiet = TRUE)
  
  cm <- confusionMatrix(preds, test_data$satisfaction, mode = "everything", positive = "Yes")
  
  lift_df <- data.frame(actual = ifelse(test_data$satisfaction == "Yes", 1, 0), prob = probs) %>% arrange(desc(prob))
  n_top <- floor(0.1 * nrow(lift_df))
  tdl_val <- ifelse(mean(lift_df$actual) > 0, mean(lift_df[1:n_top, "actual"]) / mean(lift_df$actual), 0)
  
  return(data.frame(
    Model = model_name, 
    Accuracy = cm$overall["Accuracy"], 
    AUC = auc(roc_obj), 
    GINI = (2*auc(roc_obj))-1, 
    TDL = tdl_val,
    Precision = cm$byClass["Precision"],
    Recall = cm$byClass["Recall"],
    F1 = cm$byClass["F1"]
  ))
}

final_results_t <- rbind(
  calc_metrics_final(model_glm_tuned, testData, "Logistic Regression"),
  calc_metrics_final(model_tree_tuned, testData, "Decision Tree"),
  calc_metrics_final(model_rf_tuned, testData, "Random Forest"),
  calc_metrics_final(model_gbm_tuned, testData, "Gradient Boosting"),
  calc_metrics_final(model_knn_tuned, testData, "KNN"),
  calc_metrics_final(model_nb_tuned, testData, "Naive Bayes"),
  calc_metrics_final(model_svm_tuned, testData, "SVM"),
  calc_metrics_final(model_nnet_tuned, testData, "Neural Network"),
  calc_metrics_final(model_bag_tuned, testData, "Bagging")
)

print(final_results_t %>% arrange(desc(GINI)))

final_results <- rbind(
  calc_metrics_final(model_glm, testData, "Logistic Regression"),
  calc_metrics_final(model_tree, testData, "Decision Tree"),
  calc_metrics_final(model_rf, testData, "Random Forest"),
  calc_metrics_final(model_gbm_tuned, testData, "Gradient Boosting"),
  calc_metrics_final(model_knn_tuned, testData, "KNN"),
  calc_metrics_final(model_nb_tuned, testData, "Naive Bayes"),
  calc_metrics_final(model_svm_tuned, testData, "SVM"),
  calc_metrics_final(model_nnet, testData, "Neural Network"),
  calc_metrics_final(model_bag_tuned, testData, "Bagging")
)

print(final_results %>% arrange(desc(GINI)))

library(ggplot2)

# 1. Gradient Boosting
imp_gbm <- varImp(model_gbm_tuned, scale = TRUE)
plot(imp_gbm, main = "Variable Importance: Gradient Boosting")

# 2. Neural Network
imp_nnet <- varImp(model_nnet, scale = TRUE)
plot(imp_nnet, main = "Variable Importance: Neural Network")

# 3. Logistic Regression
imp_glm <- varImp(model_glm, scale = TRUE)
plot(imp_glm, main = "Variable Importance: Logistic Regression")

# -----------------------------------------------------------------------------------------

library(reshape2)
library(ggplot2)
library(pROC)
library(caret)
library(scales)

# SUMMARY TABLES FOR UN-TUNED, TUNED, AND BEST MODELS:

# --- UN-TUNED ---

# 1. DATA PREPARATION

# A. Generate Predictions for All Models (Probabilities)
model_probs_ut <- list(
  "Logistic Regression" = predict(model_glm, testData, type = "prob")[, "Yes"],
  "Naive Bayes"         = predict(model_nb, testData, type = "prob")[, "Yes"],
  "KNN"                 = predict(model_knn, testData, type = "prob")[, "Yes"],
  "SVM"                 = predict(model_svm, testData, type = "prob")[, "Yes"],
  "Decision Tree"       = predict(model_tree, testData, type = "prob")[, "Yes"],
  "Random Forest"       = predict(model_rf, testData, type = "prob")[, "Yes"],
  "Bagging"             = predict(model_bag, testData, type = "prob")[, "Yes"],
  "Gradient Boosting"   = predict(model_gbm, testData, type = "prob")[, "Yes"],
  "Neural Network"      = predict(model_nnet, testData, type = "prob")[, "Yes"]
)

# B. Calculate Specificity & Time  Metrics
get_specificity <- function(model, data) {
  preds <- predict(model, data)
  confusionMatrix(preds, data$satisfaction, positive = "Yes")$byClass["Specificity"]
}

specs_ut <- c(
  get_specificity(model_glm, testData), get_specificity(model_nb, testData),
  get_specificity(model_knn, testData), get_specificity(model_svm, testData),
  get_specificity(model_tree, testData), get_specificity(model_rf, testData),
  get_specificity(model_bag, testData), get_specificity(model_gbm, testData),
  get_specificity(model_nnet, testData)
)

# Organize Times
times_vec_ut <- c(
  time_taken1ut[3], time_taken6ut[3], time_taken5ut[3], time_taken7ut[3],
  time_taken2ut[3], time_taken3ut[3], time_taken9ut[3], time_taken4ut[3], time_taken8ut[3]
)

# C. Build the Full Metrics Table
target_order <- c("Logistic Regression", "Naive Bayes", "KNN", "SVM", 
                  "Decision Tree", "Random Forest", "Bagging", "Gradient Boosting", 
                  "Neural Network")
metrics_full_ut <- final_results_ut[match(target_order, final_results_ut$Model), ]

# Add Specificity and Time
metrics_full_ut$Specificity <- specs_ut
metrics_full_ut$Time <- times_vec_ut

metrics_full_ut

# --- TUNED ---

# 1. DATA PREPARATION

# A. Generate Predictions for All Models (Probabilities)
model_probs_t <- list(
  "Logistic Regression" = predict(model_glm_tuned, testData, type = "prob")[, "Yes"],
  "Naive Bayes"         = predict(model_nb_tuned, testData, type = "prob")[, "Yes"],
  "KNN"                 = predict(model_knn_tuned, testData, type = "prob")[, "Yes"],
  "SVM"                 = predict(model_svm_tuned, testData, type = "prob")[, "Yes"],
  "Decision Tree"       = predict(model_tree_tuned, testData, type = "prob")[, "Yes"],
  "Random Forest"       = predict(model_rf_tuned, testData, type = "prob")[, "Yes"],
  "Bagging"             = predict(model_bag_tuned, testData, type = "prob")[, "Yes"],
  "Gradient Boosting"   = predict(model_gbm_tuned, testData, type = "prob")[, "Yes"],
  "Neural Network"      = predict(model_nnet_tuned, testData, type = "prob")[, "Yes"]
)

# B. Calculate Specificity & Time  Metrics
get_specificity <- function(model, data) {
  preds <- predict(model, data)
  confusionMatrix(preds, data$satisfaction, positive = "Yes")$byClass["Specificity"]
}

specs_t <- c(
  get_specificity(model_glm_tuned, testData), get_specificity(model_nb_tuned, testData),
  get_specificity(model_knn_tuned, testData), get_specificity(model_svm_tuned, testData),
  get_specificity(model_tree_tuned, testData), get_specificity(model_rf_tuned, testData),
  get_specificity(model_bag_tuned, testData), get_specificity(model_gbm_tuned, testData),
  get_specificity(model_nnet_tuned, testData)
)

# Organize Times
times_vec_t <- c(
  time_taken1t[3], time_taken6t[3], time_taken5t[3], time_taken7t[3],
  time_taken2t[3], time_taken3t[3], time_taken9t[3], time_taken4t[3], time_taken8t[3]
)

# C. Build the Full Metrics Table
target_order <- c("Logistic Regression", "Naive Bayes", "KNN", "SVM", 
                  "Decision Tree", "Random Forest", "Bagging", "Gradient Boosting", 
                  "Neural Network")
metrics_full_t <- final_results_t[match(target_order, final_results_t$Model), ]

# Add Specificity and Time
metrics_full_t$Specificity <- specs_t
metrics_full_t$Time <- times_vec_t

metrics_full_t

# --- BEST ---

# 1. DATA PREPARATION

# A. Generate Predictions for All Models (Probabilities)
model_probs <- list(
  "Logistic Regression" = predict(model_glm_tuned, testData, type = "prob")[, "Yes"],
  "Naive Bayes"         = predict(model_nb, testData, type = "prob")[, "Yes"],
  "KNN"                 = predict(model_knn_tuned, testData, type = "prob")[, "Yes"],
  "SVM"                 = predict(model_svm, testData, type = "prob")[, "Yes"],
  "Decision Tree"       = predict(model_tree, testData, type = "prob")[, "Yes"],
  "Random Forest"       = predict(model_rf_tuned, testData, type = "prob")[, "Yes"],
  "Bagging"             = predict(model_bag, testData, type = "prob")[, "Yes"],
  "Gradient Boosting"   = predict(model_gbm_tuned, testData, type = "prob")[, "Yes"],
  "Neural Network"      = predict(model_nnet_tuned, testData, type = "prob")[, "Yes"]
)

# B. Calculate Specificity & Time  Metrics
get_specificity <- function(model, data) {
  preds <- predict(model, data)
  confusionMatrix(preds, data$satisfaction, positive = "Yes")$byClass["Specificity"]
}

specs <- c(
  get_specificity(model_glm_tuned, testData), get_specificity(model_nb, testData),
  get_specificity(model_knn_tuned, testData), get_specificity(model_svm_tuned, testData),
  get_specificity(model_tree, testData), get_specificity(model_rf, testData),
  get_specificity(model_bag_tuned, testData), get_specificity(model_gbm_tuned, testData),
  get_specificity(model_nnet, testData)
)

# Organize Times
times_vec <- c(
  time_taken1t[3], time_taken6ut[3], time_taken5t[3], time_taken7t[3],
  time_taken2ut[3], time_taken3ut[3], time_taken9t[3], time_taken4t[3], time_taken8ut[3]
)

# C. Build the Full Metrics Table
target_order <- c("Logistic Regression", "Naive Bayes", "KNN", "SVM", 
                  "Decision Tree", "Random Forest", "Bagging", "Gradient Boosting", 
                  "Neural Network")
metrics_full <- final_results[match(target_order, final_results$Model), ]

# Add Specificity and Time
metrics_full$Specificity <- specs
metrics_full$Time <- times_vec

metrics_full

# 2. HEATMAP

# Melt data for ggplot
heatmap_data <- metrics_full %>%
  select(Model, TDL, GINI, AUC, F1, Precision, Recall, Accuracy, Specificity, Time) %>%
  melt(id.vars = "Model", variable.name = "Metric", value.name = "Value")

# Normalize Data for Coloring 

heatmap_data$NormValue <- NA
for (i in 1:nrow(heatmap_data)) {
  met <- heatmap_data$Metric[i]
  val <- heatmap_data$Value[i]
  
  if (met == "TDL") {
    # TDL is usually 1.0 to ~2.0. Scale against a theoretical max of 3.0 for better color spread
    heatmap_data$NormValue[i] <- (val - 1) / (3 - 1) 
  } else if (met %in% c("GINI", "AUC")) {
    heatmap_data$NormValue[i] <- (val - 0.5) / (1 - 0.5) # Scale from 0.5 (random) to 1.0
  } else if (met == "Time") {
    # Invert time: Short (0s) = 1 (Blue), Long (100s) = 0 (Red)
    heatmap_data$NormValue[i] <- 1 - (min(val, 100) / 100) 
  } else {
    # Metrics like Accuracy, F1 are 0-1 in R. Snippet expected 0-100.
    # We keep them 0-1 but apply the scaling logic
    heatmap_data$NormValue[i] <- val 
  }
}

# Plot
ggplot(heatmap_data, aes(x = Model, y = Metric, fill = NormValue)) +
  geom_tile(color = "white", linewidth = 0.5) +
  geom_text(aes(label = round(Value, 3)), color = "black", size = 3) +
  scale_x_discrete(position = "top") +
  scale_y_discrete(limits = rev(unique(heatmap_data$Metric))) +
  scale_fill_gradient2(
    low = "red", mid = "lightyellow", high = "lightblue", 
    midpoint = 0.5, limits = c(0, 1), na.value = "grey90"
  ) +
  theme_minimal() +
  labs(title = "Fine-Tuned Model Performance Heatmap") +
  theme(
    axis.text.x = element_text(angle = 45, hjust = 1.1),
    panel.grid = element_blank(),
    legend.position = "none",
    plot.title = element_text(hjust = 0.5, face = "bold")
  )

# 3. ROC CURVES

# Define Colors
cols <- c("blue", "red", "green3", "purple", "orange", "brown", "goldenrod", "darkcyan", "black")
names(cols) <- names(model_probs)

# Setup Plot Area
plot(NULL, xlim=c(1,0), ylim=c(0,1), xlab="False Positive Rate", ylab="True Positive Rate", main="ROC Curves")
abline(a=0, b=1, lty=2, col="gray")

# Loop through models and plot lines
auc_legend <- c()
for (mod in names(model_probs)) {
  # Calculate ROC
  roc_obj <- roc(testData$satisfaction, model_probs[[mod]], levels = c("No", "Yes"), direction = "<", quiet=TRUE)
  lines(roc_obj, col = cols[mod], lwd = 2)
  
  # Store AUC for legend
  auc_val <- round(auc(roc_obj), 3)
  auc_legend <- c(auc_legend, paste0(mod, " (", auc_val, ")"))
}

# Add Legend
legend("bottomright", legend = auc_legend, col = cols, lwd = 2, cex = 0.7)

# 4. LIFT CURVES

# 1. Prepare the Lift Data Frame
# We create a table where each column is the probability of "Yes" for a specific model
lift_df <- data.frame(satisfaction = testData$satisfaction)
for(mod in names(model_probs)){
  lift_df[[mod]] <- model_probs[[mod]]
}

# 2. Define the Formula
# This handles names with spaces (like "Random Forest") by adding backticks
predictors <- paste0("`", names(model_probs), "`", collapse = " + ")
lift_formula <- as.formula(paste("satisfaction ~", predictors))

# 3. Calculate the Lift Object using caret
lift_obj <- lift(lift_formula, data = lift_df, class = "Yes")

# 4. Generate the Plot (One Chart, All Models)
# We use the GINI and TDL from your final_results to create meaningful labels
model_labels <- paste0(
  final_results$Model, 
  " (GINI: ", round(final_results$GINI, 2), 
  ", TDL: ", round(final_results$TDL, 2), ")"
)


ggplot(lift_obj) + 
  # Add the baseline (Random Guessing diagonal)
  geom_abline(slope = 1, intercept = 0, color = "grey50", linetype = "dashed") +
  # Main Lift Curves
  geom_line(linewidth = 1) +
  # Aesthetics and Labels
  labs(
    title = "Consolidated Lift Curves: Model Performance Comparison",
    subtitle = "Cumulative gains across all 9 machine learning algorithms",
    x = "Cumulative Percentage of Customers (Sorted by Probability)",
    y = "Cumulative Percentage of Satisfied Customers Found"
  ) +
  # Use the detailed labels in the legend
  scale_color_discrete(labels = model_labels) +
  theme_minimal() +
  theme(
    legend.position = "bottom",
    legend.title = element_blank(),
    plot.title = element_text(face = "bold", hjust = 0.5),
    plot.subtitle = element_text(hjust = 0.5),
    legend.text = element_text(size = 8)
  ) +
  guides(color = guide_legend(ncol = 2)) 

# --- FINAL DUAL-AXIS BAR CHART (BASE R VERSION) ---

# 1. Define the specific order of models for the chart
# (Matching the labels: Logit, NB, KNN, SVM, Tree, RF, Bagging, Boosting, NNet)
target_order <- c("Logistic Regression", "Naive Bayes", "KNN", "SVM", 
                  "Decision Tree", "Random Forest", "Bagging", "Gradient Boosting", 
                  "Neural Network")

# 2. Extract Data in that specific order
# We match the rows in 'final_results' to the 'target_order' list
ordered_results <- final_results[match(target_order, final_results$Model), ]

# 3. Create Vectors for Plotting
OverallTDL  <- ordered_results$TDL
OverallGINI <- ordered_results$GINI
Accuracies  <- ordered_results$Accuracy * 100 # Convert to percentage

# 4. Create Time Vector
# Order: Logit, NB, KNN, SVM, Tree, RF, Bagging, Boosting, NNet
Times <- c(
  time_taken1t[3], # Logistic Regression
  time_taken6ut[3], # Naive Bayes
  time_taken5t[3], # KNN
  time_taken7ut[3], # SVM
  time_taken2ut[3], # Decision Tree
  time_taken3t[3], # Random Forest
  time_taken9ut[3], # Bagging
  time_taken4t[3], # Boosting (Gradient Boosting)
  time_taken8t[3]  # Neural Network
)

# 5. Prepare Data for Barplot
ForGraph <- data.frame(OverallTDL, OverallGINI)

# Scale axes for dual plotting
myLeftAxisLabs  <- pretty(seq(0, max(ForGraph$OverallTDL), length.out = 10))
myRightAxisLabs <- pretty(seq(0, max(ForGraph$OverallGINI), length.out = 10))

myLeftAxisAt  <- myLeftAxisLabs / max(ForGraph$OverallTDL)
myRightAxisAt <- myRightAxisLabs / max(ForGraph$OverallGINI)

ForGraph$OverallTDL1  <- ForGraph$OverallTDL / max(ForGraph$OverallTDL)
ForGraph$OverallGINI1 <- ForGraph$OverallGINI / max(ForGraph$OverallGINI)

# 6. Generate the Plot
op <- par(mar = c(6, 4, 4, 4) + 0.1) # Increased bottom margin slightly for labels

barplot(t(as.matrix(ForGraph[, c("OverallTDL1", "OverallGINI1")])), 
        beside = TRUE, 
        yaxt = "n", 
        names.arg = c("Logistic\nRegression", "Naive\nBayes", "KNN", "SVM", 
                      "Decision\nTree", "Random\nForest", "Bagging", "Boosting", 
                      "Neural\nNetwork"), 
        ylim = c(0, max(c(myLeftAxisAt, myRightAxisAt))), 
        ylab = "Top Decile Lift", 
        legend = c("TDL", "GINI"), 
        args.legend = list(x = "topright", inset = c(-0.09, -0.2)),
        main = "Performance of the Machine Learning Algorithms",
        col = c("grey30", "grey80")) # Added colors for contrast

# Add Left Axis (TDL)
axis(2, at = myLeftAxisAt, labels = myLeftAxisLabs)

# Add Right Axis (GINI)
axis(4, at = myRightAxisAt, labels = myRightAxisLabs)
mtext("GINI Coefficient", side = 4, line = 3, cex = par("cex.lab"))

# Add Time Values (Calc. time)
mtext(paste0(round(Times, 2), " sec"), 
      side = 1, line = 3, 
      cex = 0.8, 
      at = c(2, 5, 8, 11, 14, 17, 20, 23, 26))

# Add Accuracy Values (% correct)
mtext(paste0(round(Accuracies, 1), "%"), 
      side = 1, line = 4, 
      cex = 0.8, 
      at = c(2, 5, 8, 11, 14, 17, 20, 23, 26))

# Add Labels for the bottom rows
mtext("Calc. time", side = 1, line = 3, cex = 0.8, at = 0.7, adj = 1)
mtext("% Correct", side = 1, line = 4, cex = 0.8, at = 0.7, adj = 1)

par(op) # Reset parameters

# --------------------------------------------------------------





