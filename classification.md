# Programming Assignment Starter
# Part II: Classification Workflow
# Data set: Default (ISLR)
#
# This file is only a starter. You should complete the analysis,
# add your own comments, and move the final code into your PDF report.
# Do not submit this script separately unless your instructor explicitly asks for it.

# Optional packages you may find useful:
# install.packages(c("splines", "glmnet", "rpart", "rpart.plot",
#                    "randomForest", "gbm"))

set.seed(2026)

# ----------------------------
# 1. Load data from URL
# ----------------------------
default_url <- "https://vincentarelbundock.github.io/Rdatasets/csv/ISLR/Default.csv"
default_dat <- read.csv(default_url)

# Remove the Rdatasets row-index column
default_dat <- subset(default_dat, select = -X)

# Convert character columns to factors
char_cols <- names(default_dat)[sapply(default_dat, is.character)]
default_dat[char_cols] <- lapply(default_dat[char_cols], factor)

# Quick checks
str(default_dat)
summary(default_dat)

# ----------------------------
# 2. Stratified train / test split
# ----------------------------
yes_id <- which(default_dat$default == "Yes")
no_id  <- which(default_dat$default == "No")

train_yes <- sample(yes_id, size = floor(0.70 * length(yes_id)))
train_no  <- sample(no_id,  size = floor(0.70 * length(no_id)))

train_id <- c(train_yes, train_no)
train <- default_dat[train_id, ]
test  <- default_dat[-train_id, ]

# ----------------------------
# 3. Helper functions
# ----------------------------
prob_to_class <- function(prob, cutoff = 0.5) {
  ifelse(prob >= cutoff, "Yes", "No")
}

misclass_rate <- function(truth, pred_class) {
  mean(as.character(truth) != as.character(pred_class))
}

conf_mat <- function(truth, pred_class) {
  table(Truth = truth, Predicted = pred_class)
}

# ----------------------------
# 4. Exploratory data analysis
# ----------------------------
# TODO:
# (a) Show class balance.
# (b) Create at least one plot of predictors by class.
# (c) Comment briefly on class imbalance in your report.

# Example placeholders:
# table(train$default)
# boxplot(balance ~ default, data = train)
# plot(train$income, train$balance, col = train$default)

# ----------------------------
# 5. Baseline logistic regression
# ----------------------------
# TODO:
# Fit the baseline model:
# default ~ balance + income + student
#
# Example placeholder:
# fit_glm <- glm(default ~ balance + income + student,
#                data = train, family = binomial())
# summary(fit_glm)
#
# prob_glm_test <- predict(fit_glm, newdata = test, type = "response")
# class_glm_test <- prob_to_class(prob_glm_test, cutoff = 0.5)
# conf_mat(test$default, class_glm_test)
# misclass_rate(test$default, class_glm_test)

# ----------------------------
# 6. Extended or nonlinear logistic model
# ----------------------------
# TODO:
# Add at least one extension. Examples:
# - polynomial term for balance
# - spline term for balance
# - interaction involving student
#
# Tune complexity using cross-validation on the training data only.
#
# Suggested packages:
# - splines
#
# Example placeholders:
# fit_poly_glm <- glm(default ~ poly(balance, 2) + income + student,
#                     data = train, family = binomial())
# fit_ns_glm   <- glm(default ~ ns(balance, df = 4) + income + student,
#                     data = train, family = binomial())

# ----------------------------
# 7. Classification tree
# ----------------------------
# TODO:
# Fit a classification tree and prune it using cross-validation
# or another principled complexity-control rule.
#
# Suggested packages:
# - rpart
# - rpart.plot
#
# Example placeholders:
# fit_tree <- rpart::rpart(default ~ balance + income + student,
#                          data = train, method = "class")
# printcp(fit_tree)
# plotcp(fit_tree)

# ----------------------------
# 8. Ensemble classifiers
# ----------------------------
# TODO:
# Fit the following if possible:
# - bagging
# - random forest
# - boosting
#
# Notes:
# - Bagging can be approximated with randomForest if mtry
#   equals the full number of predictors used by the model.
# - Keep the test set untouched until the final evaluation.
#
# Suggested packages:
# - randomForest
# - gbm
#
# Example note:
# fit_bag <- randomForest::randomForest(default ~ balance + income + student,
#                                       data = train,
#                                       mtry = 3,   # full number of predictors
#                                       ntree = 500)

# ----------------------------
# 9. Final comparison table
# ----------------------------
# TODO:
# Create one final classification comparison table.
# At minimum, include:
# - baseline logistic regression
# - extended / nonlinear logistic regression
# - classification tree
# - bagging
# - random forest
# - boosting
#
# Suggested outputs:
# - confusion matrix
# - misclassification rate
# - a short discussion of interpretability vs accuracy

# ----------------------------
# 10. Final comments
# ----------------------------
# TODO:
# In the report, explain:
# - Which model was most interpretable?
# - Which model predicted best?
# - Did class imbalance affect your interpretation?