############################################################
# Linear programming and game theory with lpSolve
#
# This script contains:
# Part 1: Blending / production-planning linear programme
# Part 2: Two-player zero-sum game solved as a linear programme
############################################################

############################################################
# Load required package
############################################################
library(lpSolve)

############################################################
# ==========================================================
# PART 2: BLENDING AND PRODUCTION PLANNING PROBLEM
# ==========================================================
############################################################

# Decision Variable Order:
# 1  x_CS  (Spring - Cotton)
# 2  x_WS  (Spring - Wool)
# 3  x_SS  (Spring - Silk)
# 4  x_CA  (Autumn - Cotton)
# 5  x_WA  (Autumn - Wool)
# 6  x_SA  (Autumn - Silk)
# 7  x_CW  (Winter - Cotton)
# 8  x_WW  (Winter - Wool)
# 9  x_SW  (Winter - Silk)

# ----------------------------------------------------------
# Objective Function Coefficients
# Profit = Sales Price - Production Cost - Purchase Cost
# ----------------------------------------------------------

profit <- c(
  62 - 7  - 40,   # x_CS
  62 - 7  - 46,   # x_WS
  62 - 7  - 52,   # x_SS
  47 - 4  - 40,   # x_CA
  47 - 4  - 46,   # x_WA
  47 - 4  - 52,   # x_SA
  71 - 12 - 40,   # x_CW
  71 - 12 - 46,   # x_WW
  71 - 12 - 52    # x_SW
)

# ----------------------------------------------------------
# Demand Constraints
# ----------------------------------------------------------

A_demand <- matrix(0, nrow = 3, ncol = 9)

# Spring
A_demand[1, 1:3] <- 1
# Autumn
A_demand[2, 4:6] <- 1
# Winter
A_demand[3, 7:9] <- 1

b_demand <- c(3500, 4400, 4800)

# ----------------------------------------------------------
# Minimum Proportion Constraints
# ----------------------------------------------------------

A_prop <- matrix(0, nrow = 9, ncol = 9)
b_prop <- rep(0, 9)
row <- 1

props <- list(
  Spring = c(C = 0.51, W = 0.10, S = 0.02),
  Autumn = c(C = 0.40, W = 0.20, S = 0.03),
  Winter = c(C = 0.38, W = 0.30, S = 0.04)
)

for (j in 1:3) {
  p <- if (j == 1) props$Spring else if (j == 2) props$Autumn else props$Winter
  start <- (j - 1) * 3 + 1
  
  # Cotton constraint
  A_prop[row, start:(start + 2)] <- c(-1 + p["C"], p["C"], p["C"])
  row <- row + 1
  
  # Wool constraint
  A_prop[row, start:(start + 2)] <- c(p["W"], -1 + p["W"], p["W"])
  row <- row + 1
  
  # Silk constraint
  A_prop[row, start:(start + 2)] <- c(p["S"], p["S"], -1 + p["S"])
  row <- row + 1
}

# ----------------------------------------------------------
# Combine Constraints
# ----------------------------------------------------------

A <- rbind(A_demand, A_prop)
b <- c(b_demand, b_prop)
dir <- rep("<=", nrow(A))

# ----------------------------------------------------------
# Solve LP for Part 2
# ----------------------------------------------------------

solution_Q2 <- lp(
  direction   = "max",
  objective.in = profit,
  const.mat   = A,
  const.dir   = dir,
  const.rhs   = b
)

# ----------------------------------------------------------
# Output Results for Part 2
# ----------------------------------------------------------

cat("========== PART 2 RESULTS ==========\n")
cat("Optimal Profit:\n")
print(solution_Q2$objval)

cat("\nOptimal Decision Variables (x_ij):\n")
print(solution_Q2$solution)

############################################################
# ==========================================================
# PART 3: ZERO-SUM GAME – PARLOR GAME
# ==========================================================
############################################################

# Strategy Order:
# 1 WRB
# 2 WBR
# 3 RWB
# 4 RBW
# 5 BWR
# 6 BRW

# ----------------------------------------------------------
# Payoff Matrix (Player I)
# ----------------------------------------------------------

A_game <- matrix(c(
  0,   0,   0, -160,  160,   0,
  0,   0, -160,   0,    0, 160,
  0, 160,   0,    0,    0,-160,
  160,  0,   0,    0, -160,   0,
  -160,  0,   0,  160,    0,   0,
  0,-160, 160,    0,    0,   0
), nrow = 6, byrow = TRUE)

# ----------------------------------------------------------
# Player I LP (Maximisation)
# ----------------------------------------------------------

obj_I <- c(rep(0, 6), 1)

A_I <- matrix(0, nrow = 7, ncol = 7)
b_I <- c(rep(0, 6), 1)
dir_I <- c(rep(">=", 6), "=")

for (j in 1:6) {
  A_I[j, 1:6] <- A_game[, j]
  A_I[j, 7] <- -1
}

A_I[7, 1:6] <- 1

solution_I <- lp(
  direction   = "max",
  objective.in = obj_I,
  const.mat   = A_I,
  const.dir   = dir_I,
  const.rhs   = b_I
)

# ----------------------------------------------------------
# Player II LP (Minimisation)
# ----------------------------------------------------------

obj_II <- c(rep(0, 6), 1)

A_II <- matrix(0, nrow = 7, ncol = 7)
b_II <- c(rep(0, 6), 1)
dir_II <- c(rep("<=", 6), "=")

for (i in 1:6) {
  A_II[i, 1:6] <- A_game[i, ]
  A_II[i, 7] <- -1
}

A_II[7, 1:6] <- 1

solution_II <- lp(
  direction   = "min",
  objective.in = obj_II,
  const.mat   = A_II,
  const.dir   = dir_II,
  const.rhs   = b_II
)

# ----------------------------------------------------------
# Output Results for Part 3
# ----------------------------------------------------------

cat("\n========== PART 3 RESULTS ==========\n")

cat("\nPlayer I Optimal Mixed Strategy:\n")
print(solution_I$solution[1:6])

cat("\nGame Value (Player I):\n")
print(solution_I$solution[7])

cat("\nPlayer II Optimal Mixed Strategy:\n")
print(solution_II$solution[1:6])

cat("\nGame Value (Player II):\n")
print(solution_II$solution[7])

############################################################
# END OF SCRIPT
############################################################
