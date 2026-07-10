-- MySQL Schema for Waste Management Recommendation System
-- This file is for manual database setup if needed. Django migrations will also create these automatically.

CREATE DATABASE IF NOT EXISTS waste_management;
USE waste_management;

-- 1. Users Table (Django wraps this in auth_user, but we define custom mapping if needed)
CREATE TABLE IF NOT EXISTS auth_user (
    id INT AUTO_INCREMENT PRIMARY KEY,
    username VARCHAR(150) NOT NULL UNIQUE,
    email VARCHAR(254) NOT NULL,
    password VARCHAR(128) NOT NULL,
    first_name VARCHAR(150),
    last_name VARCHAR(150),
    is_superuser BOOLEAN DEFAULT FALSE,
    is_staff BOOLEAN DEFAULT FALSE,
    is_active BOOLEAN DEFAULT TRUE,
    date_joined DATETIME DEFAULT CURRENT_TIMESTAMP
);

-- 2. Datasets Table
CREATE TABLE IF NOT EXISTS Datasets (
    dataset_id BIGINT AUTO_INCREMENT PRIMARY KEY,
    file_name VARCHAR(255) NOT NULL,
    file_path VARCHAR(100) NOT NULL,
    upload_date DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    uploaded_by_id INT NOT NULL,
    FOREIGN KEY (uploaded_by_id) REFERENCES auth_user(id) ON DELETE CASCADE
);

-- 3. Training_Results Table
CREATE TABLE IF NOT EXISTS Training_Results (
    result_id BIGINT AUTO_INCREMENT PRIMARY KEY,
    dataset_id BIGINT NOT NULL,
    silhouette_score DOUBLE NOT NULL,
    davies_bouldin_score DOUBLE NOT NULL,
    calinski_harabasz_score DOUBLE NOT NULL,
    training_date DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (dataset_id) REFERENCES Datasets(dataset_id) ON DELETE CASCADE
);

-- 4. Predictions Table
CREATE TABLE IF NOT EXISTS Predictions (
    prediction_id BIGINT AUTO_INCREMENT PRIMARY KEY,
    user_id INT NOT NULL,
    waste_type VARCHAR(100) NOT NULL,
    
    -- Inputs
    weight DOUBLE,
    moisture_content DOUBLE,
    toxicity_level DOUBLE,
    recyclability_score DOUBLE,
    processing_cost DOUBLE,
    recovery_rate DOUBLE,
    material_category VARCHAR(100),
    
    cluster_result VARCHAR(50) NOT NULL,
    recommendation TEXT NOT NULL,
    prediction_date DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (user_id) REFERENCES auth_user(id) ON DELETE CASCADE
);
