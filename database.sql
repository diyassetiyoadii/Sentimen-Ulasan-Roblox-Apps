-- ============================================================
-- database.sql
-- Roblox Sentiment Analysis - Database Schema
-- Jalankan file ini di phpMyAdmin atau MySQL CLI
-- ============================================================

-- 1. Buat dan gunakan database
CREATE DATABASE IF NOT EXISTS roblox_sentiment_db
    CHARACTER SET utf8mb4
    COLLATE utf8mb4_unicode_ci;

USE roblox_sentiment_db;

-- ============================================================
-- 2. Tabel Data Ulasan Roblox
-- ============================================================
CREATE TABLE IF NOT EXISTS ulasan_roblox (
    id               INT AUTO_INCREMENT PRIMARY KEY,
    review_text      TEXT NOT NULL,
    score            INT NOT NULL COMMENT 'Rating 1-5 dari Google Play',
    label_sentiment  VARCHAR(20) NOT NULL COMMENT 'Positif / Netral / Negatif',
    processed_text   TEXT COMMENT 'Teks setelah preprocessing',
    created_at       TIMESTAMP DEFAULT CURRENT_TIMESTAMP
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- ============================================================
-- 3. Tabel Hasil Evaluasi Model
-- ============================================================
CREATE TABLE IF NOT EXISTS hasil_evaluasi (
    id              INT AUTO_INCREMENT PRIMARY KEY,
    model_name      VARCHAR(100) COMMENT 'Nama model ML',
    accuracy        FLOAT COMMENT 'Nilai Accuracy (0-1)',
    precision_score FLOAT COMMENT 'Nilai Precision macro avg',
    recall_score    FLOAT COMMENT 'Nilai Recall macro avg',
    f1_score        FLOAT COMMENT 'Nilai F1-Score macro avg',
    auc_score       FLOAT COMMENT 'Nilai AUC macro OvR',
    created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- ============================================================
-- 4. Tabel Riwayat Prediksi
-- ============================================================
CREATE TABLE IF NOT EXISTS riwayat_prediksi (
    id                   INT AUTO_INCREMENT PRIMARY KEY,
    input_text           TEXT COMMENT 'Teks ulasan asli dari user',
    processed_text       TEXT COMMENT 'Teks setelah preprocessing',
    predicted_label      VARCHAR(20) COMMENT 'Positif / Netral / Negatif',
    probability_negatif  FLOAT COMMENT 'Probabilitas kelas Negatif',
    probability_netral   FLOAT COMMENT 'Probabilitas kelas Netral',
    probability_positif  FLOAT COMMENT 'Probabilitas kelas Positif',
    model_used           VARCHAR(100) DEFAULT 'Best Model' COMMENT 'Nama model yang digunakan',
    created_at           TIMESTAMP DEFAULT CURRENT_TIMESTAMP
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- ============================================================
-- 5. Verifikasi tabel
-- ============================================================
SHOW TABLES;
