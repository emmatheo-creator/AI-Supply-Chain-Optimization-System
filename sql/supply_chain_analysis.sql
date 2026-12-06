-- AI-Based Supply Chain Demand Forecasting, Inventory and Transportation Cost Optimization
-- SQL analysis queries extracted from AI_Supply_Chain_Optimization.ipynb
-- Database: SQLite
-- Table: supply_chain

-- 1. Check the number of records in the SQL table
SELECT COUNT(*) AS total_records
FROM supply_chain;


-- 2. Find the top 10 products by total quantity ordered
SELECT
    "Product Name",
    SUM("Order Item Quantity") AS total_demand
FROM supply_chain
GROUP BY "Product Name"
ORDER BY total_demand DESC
LIMIT 10;


-- 3. Analyze total demand by product category
SELECT
    "Category Name",
    SUM("Order Item Quantity") AS total_demand
FROM supply_chain
GROUP BY "Category Name"
ORDER BY total_demand DESC;


-- 4. Analyze monthly product demand
SELECT
    strftime('%Y-%m', "order date (DateOrders)") AS month,
    SUM("Order Item Quantity") AS total_demand
FROM supply_chain
GROUP BY month
ORDER BY month;


-- 5. Analyze demand across different markets
SELECT
    Market,
    SUM("Order Item Quantity") AS total_demand
FROM supply_chain
GROUP BY Market
ORDER BY total_demand DESC;


-- 6. Find the top 10 countries by total demand
SELECT
    "Order Country",
    SUM("Order Item Quantity") AS total_demand
FROM supply_chain
GROUP BY "Order Country"
ORDER BY total_demand DESC
LIMIT 10;


-- 7. Retrieve demand and shipping-time data for inventory analysis
SELECT
    "Product Name",
    SUM("Order Item Quantity") AS total_demand,
    AVG("Days for shipping (real)") AS avg_lead_time,
    MIN("order date (DateOrders)") AS first_order_date,
    MAX("order date (DateOrders)") AS last_order_date
FROM supply_chain
GROUP BY "Product Name"
ORDER BY total_demand DESC
LIMIT 10;

-- Note:
-- The notebook calculates period_days, daily_demand, safety_stock,
-- and reorder_point in Python after running query 7.
-- Shipping days are used as a proxy for lead time in that analysis.
