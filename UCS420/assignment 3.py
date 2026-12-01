import pandas as pd

# 1. Create a DataFrame

data = {
    'Tid': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'Refund': ['Yes', 'No', 'No', 'Yes', 'No', 'No', 'Yes', 'No', 'No', 'No'],
    'Marital Status': ['Single', 'Married', 'Single', 'Married', 'Divorced', 'Married', 'Divorced', 'Single', 'Married', 'Single'],
    'Taxable Income': ['125K', '100K', '70K', '120K', '95K', '60K', '220K', '85K', '75K', '90K'],
    'Cheat': ['No', 'No', 'No', 'No', 'Yes', 'No', 'No', 'Yes', 'No', 'Yes']
}

df = pd.DataFrame(data)
print(df)


# 2. Locate rows 0, 4, 7 and 8

print(df.loc[[0, 4, 7, 8]])


# 3. Navigate the DataFrame

# i. Select rows from index 3 to 7
print(df.loc[3:7])

# ii. Select rows from index 4 to 8 and columns 2 to 4
print(df.iloc[4:9, 2:5])

# iii. Select all rows with columns 1 to 3
print(df.iloc[:, 1:4])


# 4. Read a CSV file and display its first five rows

iris = pd.read_csv("iris.csv")
print(iris.head())


# 5. Delete row 4 and column 3 from the CSV file

iris = iris.drop(index=4)
iris = iris.drop(columns=iris.columns[3])
print(iris)


# 6. Create employees.csv and perform operations

employees = {
    'Employee_ID': [101, 102, 103, 104, 105],
    'Name': ['Alice', 'Bob', 'Charlie', 'Diana', 'Edward'],
    'Department': ['HR', 'IT', 'IT', 'Marketing', 'Sales'],
    'Age': [29, 34, 41, 28, 38],
    'Salary': [50000, 70000, 65000, 55000, 60000],
    'Years_of_Experience': [4, 8, 10, 3, 12],
    'Joining_Date': ['2020-03-15', '2017-07-19', '2013-06-01', '2021-02-10', '2010-11-25'],
    'Gender': ['Female', 'Male', 'Male', 'Female', 'Male'],
    'Bonus': [5000, 7000, 6000, 4500, 5000],
    'Rating': [4.5, 4.0, 3.8, 4.7, 3.5]
}

df = pd.DataFrame(employees)
df.to_csv("employees.csv", index=False)

df = pd.read_csv("employees.csv")

# a. Shape of DataFrame
print("Shape:", df.shape)

# b. Summary of DataFrame
print(df.info())

# c. Descriptive statistics
print(df.describe())

# d. Display first 5 and last 3 rows
print("First 5 rows:")
print(df.head(5))

print("Last 3 rows:")
print(df.tail(3))

# e. Calculate statistics

# i. Average salary
print("Average Salary:", df['Salary'].mean())

# ii. Total bonus
print("Total Bonus:", df['Bonus'].sum())

# iii. Youngest employee's age
print("Youngest Age:", df['Age'].min())

# iv. Highest performance rating
print("Highest Rating:", df['Rating'].max())

# f. Sort DataFrame by Salary in descending order
df = df.sort_values(by='Salary', ascending=False)
print(df)

# g. Add performance category column
def category(rating):
    if rating >= 4.5:
        return 'Excellent'
    elif rating >= 4.0:
        return 'Good'
    else:
        return 'Average'

df['Performance'] = df['Rating'].apply(category)
print(df)

# h. Identify missing values
print(df.isnull().sum())

# i. Rename Employee_ID column to ID
df = df.rename(columns={'Employee_ID': 'ID'})
print(df)

# j. Find employees

# i. Employees with more than 5 years of experience
print(df[df['Years_of_Experience'] > 5])

# ii. Employees belonging to IT department
print(df[df['Department'] == 'IT'])

# k. Add Tax column (10% of Salary)
df['Tax'] = df['Salary'] * 0.10
print(df)

# l. Save modified DataFrame to a new CSV file
df.to_csv("modified_employees.csv", index=False)
print("Modified DataFrame saved successfully.")
