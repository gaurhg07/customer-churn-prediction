CREATE DATABASE customer_churn_db;
SHOW DATABASES;
USE customer_churn_db;
CREATE TABLE customers (
    RowNumber INT,
    CustomerId BIGINT PRIMARY KEY,
    Surname VARCHAR(100),
    CreditScore DECIMAL(10,2),
    Geography VARCHAR(50),
    Gender VARCHAR(20),
    Age DECIMAL(5,2),
    Tenure INT,
    Balance DECIMAL(15,2),
    NumOfProducts INT,
    HasCrCard TINYINT,
    IsActiveMember TINYINT,
    EstimatedSalary DECIMAL(15,2),
    Exited TINYINT
);
SHOW TABLES;
SELECT * FROM customers;
SELECT COUNT(*) 
FROM customers;
SELECT *
FROM customers
LIMIT 10;
SELECT CustomerId, Geography, Age, Balance, Exited
FROM customers
LIMIT 10;
SELECT Exited, COUNT(*) AS Total_Customers
FROM customers
GROUP BY Exited;

/* Day 2 */

USE customer_churn_db;
SHOW TABLES;
SELECT * FROM customers;
SELECT CustomerId, Geography, Age, Balance
FROM customers;
SELECT *
FROM customers
LIMIT 10;
SELECT *
FROM customers
WHERE Age > 40;
SELECT *
FROM customers
WHERE Geography = 'France';
SELECT *
FROM customers
WHERE Exited = 1;
SELECT CustomerId, Geography, Balance
FROM customers
WHERE Balance > 100000;
SELECT *
FROM customers
WHERE IsActiveMember = 0
AND Exited = 1;
SELECT DISTINCT Geography
FROM customers;
SELECT DISTINCT Gender
FROM customers;
SELECT DISTINCT NumOfProducts
FROM customers;
SELECT CustomerId, Balance
FROM customers
ORDER BY Balance DESC;

SELECT CustomerId, CreditScore
FROM customers
ORDER BY CreditScore ASC;
SELECT CustomerId, Geography, Balance
FROM customers
ORDER BY Balance DESC
LIMIT 10;
SELECT COUNT(*) AS Total_Customers
FROM customers;
SELECT AVG(Age) AS Average_Age
FROM customers;
SELECT AVG(Balance) AS Average_Balance
FROM customers;
SELECT MAX(Balance) AS Highest_Balance
FROM customers;
SELECT SUM(Balance) AS Total_Balance
FROM customers;
SELECT Geography, COUNT(*) AS Total_Customers
FROM customers
GROUP BY Geography;
SELECT Gender, COUNT(*) AS Total_Customers
FROM customers
GROUP BY Gender;
SELECT Geography, COUNT(*) AS Churned_Customers
FROM customers
WHERE Exited = 1
GROUP BY Geography;
SELECT Geography, AVG(Balance) AS Average_Balance
FROM customers
GROUP BY Geography;
SELECT Exited, COUNT(*) AS Total_Customers
FROM customers
GROUP BY Exited;

SELECT
    COUNT(*) AS Total_Customers,
    SUM(Exited) AS Churned_Customers,
    ROUND(SUM(Exited) * 100.0 / COUNT(*), 2) AS Churn_Rate
FROM customers;
SELECT Geography, COUNT(*) AS Churned_Customers
FROM customers
WHERE Exited = 1
GROUP BY Geography
HAVING COUNT(*) > 1000;

/* DAY 3 */

SELECT *
FROM customers
WHERE Geography IN ('France', 'Germany');
SELECT CustomerId, NumOfProducts
FROM customers
WHERE NumOfProducts IN (1, 2);
SELECT CustomerId, Age
FROM customers
WHERE Age BETWEEN 25 AND 40;
SELECT CustomerId, CreditScore
FROM customers
WHERE CreditScore BETWEEN 600 AND 750;
SELECT *
FROM customers
WHERE Surname LIKE 'A%';
SELECT *
FROM customers
WHERE Surname LIKE '%n';
SELECT *
FROM customers
WHERE Surname LIKE '%son%';
SELECT *
FROM customers
WHERE Surname LIKE '_____';
SELECT
    CustomerId,
    Age,
    CASE
        WHEN Age < 30 THEN 'Young'
        WHEN Age BETWEEN 30 AND 50 THEN 'Middle Age'
        ELSE 'Senior'
    END AS Age_Group
FROM customers;
SELECT
    CustomerId,
    Exited,
    CASE
        WHEN Exited = 1 THEN 'Churned'
        ELSE 'Retained'
    END AS Customer_Status
FROM customers;

SELECT
    CustomerId,
    Balance,
    CASE
        WHEN Balance = 0 THEN 'Zero Balance'
        WHEN Balance < 50000 THEN 'Low Balance'
        WHEN Balance < 150000 THEN 'Medium Balance'
        ELSE 'High Balance'
    END AS Balance_Category
FROM customers;
SELECT *
FROM customers
WHERE Surname IS NULL;
SELECT COUNT(*) AS Missing_Surnames
FROM customers
WHERE Surname IS NULL;
SELECT
    CustomerId,
    IFNULL(Surname, 'Unknown') AS Customer_Name
FROM customers;

SELECT CustomerId, Balance
FROM customers
WHERE Balance > (
    SELECT AVG(Balance)
    FROM customers
);

SELECT CustomerId, Age
FROM customers
WHERE Age > (
    SELECT AVG(Age)
    FROM customers
);

SELECT
    CASE
        WHEN Age < 30 THEN 'Young'
        WHEN Age BETWEEN 30 AND 50 THEN 'Middle Age'
        ELSE 'Senior'
    END AS Age_Group,
    COUNT(*) AS Total_Customers
FROM customers
GROUP BY Age_Group;

SELECT
    CASE
        WHEN Age < 30 THEN 'Young'
        WHEN Age BETWEEN 30 AND 50 THEN 'Middle Age'
        ELSE 'Senior'
    END AS Age_Group,
    COUNT(*) AS Total_Customers,
    SUM(Exited) AS Churned_Customers,
    ROUND(SUM(Exited) * 100.0 / COUNT(*), 2) AS Churn_Rate
FROM customers
GROUP BY Age_Group
ORDER BY Churn_Rate DESC;

SELECT
    Geography,
    COUNT(*) AS Total_Customers,
    SUM(Exited) AS Churned_Customers,
    ROUND(SUM(Exited) * 100.0 / COUNT(*), 2) AS Churn_Rate
FROM customers
GROUP BY Geography
ORDER BY Churn_Rate DESC;

SELECT
    IsActiveMember,
    COUNT(*) AS Total_Customers,
    SUM(Exited) AS Churned_Customers,
    ROUND(SUM(Exited) * 100.0 / COUNT(*), 2) AS Churn_Rate
FROM customers
GROUP BY IsActiveMember;

SELECT
    CustomerId,
    Geography,
    Age,
    Balance
FROM customers
WHERE Exited = 1
AND Balance > 100000
ORDER BY Balance DESC;

/* DAY 4 */

USE customer_churn_db;
SHOW TABLES;
SELECT c.CustomerId, c.Geography, a.IsActiveMember
FROM customers c
INNER JOIN customer_activity a
ON c.CustomerId = a.CustomerId;
USE customer_churn_db;
CREATE TABLE customer_activity AS
SELECT CustomerId, IsActiveMember
FROM customers;

SHOW TABLES;
SELECT * FROM customer_activity LIMIT 5;

SELECT c.CustomerId, c.Geography, a.IsActiveMember
FROM customers c
INNER JOIN customer_activity a
ON c.CustomerId = a.CustomerId;

SELECT c.CustomerId, c.Geography, a.IsActiveMember
FROM customers c
LEFT JOIN customer_activity a
ON c.CustomerId = a.CustomerId;

SELECT c.CustomerId, c.Geography, a.IsActiveMember
FROM customers c
RIGHT JOIN customer_activity a
ON c.CustomerId = a.CustomerId;
SELECT
    c.CustomerId,
    c.Geography,
    c.Age,
    a.IsActiveMember
FROM customers c
INNER JOIN customer_activity a
ON c.CustomerId = a.CustomerId;

WITH country_data AS (
    SELECT
        Geography,
        COUNT(*) AS total_customers,
        SUM(Exited) AS churned_customers
    FROM customers
    GROUP BY Geography
)

SELECT
    CustomerId,
    Geography,
    Balance,
    ROW_NUMBER() OVER(
        ORDER BY Balance DESC
    ) AS row_num
FROM customers;

SELECT
    CustomerId,
    Geography,
    Balance,
    RANK() OVER(
        ORDER BY Balance DESC
    ) AS customer_rank
FROM customers;

SELECT
    CustomerId,
    Geography,
    Balance,
    RANK() OVER(
        PARTITION BY Geography
        ORDER BY Balance DESC
    ) AS country_rank
FROM customers;

SELECT
    CustomerId,
    Geography,
    Exited,
    SUM(Exited) OVER(
        PARTITION BY Geography
    ) AS country_churned
FROM customers;