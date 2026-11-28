###############################################################
# Aggregation functions on the Energy Efficiency (ENB) dataset
# Data understanding, transformation, and WAM / WPM / OWA / Choquet model fitting
###############################################################

###############################################################
# T1 — Understanding the Data
###############################################################

the.data <- as.matrix(read.table("ENB.txt"))

set.seed(2026)     # any fixed seed for a reproducible random sample

num.samples <- nrow(the.data)
num.col <- ncol(the.data)
num.row <- 650          # size of the random sample

my.data <- the.data[sample(1:num.samples, num.row), 1:num.col]

# --- Scatter Plots ---
par(mfrow = c(2, 3))
plot(my.data[, 1], my.data[, 6], main = "X1 vs Y")
plot(my.data[, 2], my.data[, 6], main = "X2 vs Y")
plot(my.data[, 3], my.data[, 6], main = "X3 vs Y")
plot(my.data[, 4], my.data[, 6], main = "X4 vs Y")
plot(my.data[, 5], my.data[, 6], main = "X5 vs Y")

# --- Histograms ---
par(mfrow = c(2, 3))
hist(my.data[, 1], main = "Histogram X1")
hist(my.data[, 2], main = "Histogram X2")
hist(my.data[, 3], main = "Histogram X3")
hist(my.data[, 4], main = "Histogram X4")
hist(my.data[, 5], main = "Histogram X5")
hist(my.data[, 6], main = "Histogram Y")

###############################################################
# T2 — Data Transformations
###############################################################

# Min–max normalisation function
minmax <- function(x) {
  (x - min(x)) / (max(x) - min(x))
}

# Select four X variables + Y
X1t <- minmax(my.data[, 1])
X2t <- minmax(my.data[, 2])
X3t <- minmax(my.data[, 3])
X5t <- minmax(my.data[, 5])
Yt <- minmax(my.data[, 6])

data.transformed <- cbind(X1t, X2t, X3t, X5t, Yt)

write.table(data.transformed, "transformed.txt")

###############################################################
# T3 — Model Fitting and Evaluation
###############################################################

source("AggWaFit.R")   # aggregation-function fitting helpers (not included)

data.transformed <- as.matrix(read.table("transformed.txt"))

X <- data.transformed[, 1:4]
Y <- data.transformed[, 5]

# --- WAM Model ---
fit.QAM(cbind(X, Y),
        output.1 = "wam_output.txt",
        stats.1 = "wam_stats.txt",
        g = AM,
        g.inv = invAM)

# --- WPM (p = 0.5) ---
fit.QAM(cbind(X, Y),
        output.1 = "wpm05_output.txt",
        stats.1 = "wpm05_stats.txt",
        g = PM05,
        g.inv = invPM05)

# --- WPM (p = 2) ---
fit.QAM(cbind(X, Y),
        output.1 = "wpm2_output.txt",
        stats.1 = "wpm2_stats.txt",
        g = QM,
        g.inv = invQM)

# --- OWA ---
fit.OWA(cbind(X, Y),
        output.1 = "owa_output.txt",
        stats.1 = "owa_stats.txt")

###############################################################
# T4 — Prediction using Best Model (WPM p=2)
###############################################################

# Select weights from wpm2_stats
wpm2.stats <- read.table("wpm2_stats.txt", fill = TRUE)
wpm2.weights <- as.numeric(wpm2.stats[6:9, 2])

# Safe min–max scaling for new values
safe.minmax <- function(col, value) {
  r <- max(col) - min(col)
  if (r == 0) return(0.5)
  (value - min(col)) / r
}

new.X1 <- safe.minmax(my.data[, 1], 23.5)
new.X2 <- safe.minmax(my.data[, 2], 35.87125)
new.X3 <- safe.minmax(my.data[, 3], 24.89)
new.X5 <- safe.minmax(my.data[, 5], 758.55)

new.X <- c(new.X1, new.X2, new.X3, new.X5)

# Weighted Power Mean (p=2)
p <- 2
num <- sum(wpm2.weights * (new.X ^ p))
pred.scaled <- num^(1 / p)

# Reverse min–max for original Y
Y.min <- min(my.data[, 6])
Y.max <- max(my.data[, 6])

pred.Y <- pred.scaled * (Y.max - Y.min) + Y.min

cat("Predicted Y =", pred.Y, "\n")
###############################################################
# END OF FILE
###############################################################
