import pulp as pl

# QUESTION 1: LINEAR PROGRAMMING MODEL

# Create maximization problem
model = pl.LpProblem("Law_Firm_Optimization", pl.LpMaximize)

# Decision variables
L = pl.LpVariable("Lecturer_Lawsuits", lowBound=0, cat="Integer")
M = pl.LpVariable("Medical_Lawsuits", lowBound=0, cat="Integer")

# Objective function: Maximize profit
model += 1 * L + 5 * M

# Constraints
# 6L + 10M <= 30 (Person Months)
model += 6 * L + 10 * M <= 30
# 5L + 3M <= 15 (Expert Witnesses)
model += 5 * L + 3 * M <= 15
# L <= 4 (Lecturer Limit)
model += L <= 4

# Solve
model.solve(pl.PULP_CBC_CMD(msg=False))

# Get values into variables
optimal_L = int(pl.value(L))
optimal_M = int(pl.value(M))
max_profit = pl.value(model.objective)

# Print results using variables
print(f"Status: {pl.LpStatus[model.status]}")
print(f"Optimal Lecturer Lawsuits (L): {optimal_L}")
print(f"Optimal Medical Lawsuits (M): {optimal_M}")
print(f"Maximum Profit: {max_profit} million euros\n")


