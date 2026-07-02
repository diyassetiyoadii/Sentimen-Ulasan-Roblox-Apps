import mysql.connector
from mysql.connector import Error
import streamlit as st
from datetime import datetime

# ============================================================
# KONFIGURASI DATABASE
# ============================================================
DB_CONFIG = {
    'host': 'localhost',
    'user': 'root',
    'password': '',          # kosong untuk XAMPP default
    'database': 'roblox_sentiment_db',
    'port': 3306
}


def get_connection():
    """Buat koneksi ke database MySQL."""
    try:
        conn = mysql.connector.connect(**DB_CONFIG)
        return conn
    except Error as e:
        return None


def init_db():
    """
    Buat database dan tabel jika belum ada.
    Dipanggil saat pertama kali aplikasi dijalankan.
    """
    try:
        # Koneksi tanpa database dulu (untuk CREATE DATABASE)
        conn = mysql.connector.connect(
            host=DB_CONFIG['host'],
            user=DB_CONFIG['user'],
            password=DB_CONFIG['password'],
            port=DB_CONFIG['port']
        )
        cursor = conn.cursor()

        # Buat database jika belum ada
        cursor.execute("CREATE DATABASE IF NOT EXISTS roblox_sentiment_db CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;")
        cursor.execute("USE roblox_sentiment_db;")

        # Tabel 1: Data Ulasan
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS ulasan_roblox (
                id INT AUTO_INCREMENT PRIMARY KEY,
                review_text TEXT NOT NULL,
                score INT NOT NULL,
                label_sentiment VARCHAR(20) NOT NULL,
                processed_text TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)

        # Tabel 2: Hasil Evaluasi Model
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS hasil_evaluasi (
                id INT AUTO_INCREMENT PRIMARY KEY,
                model_name VARCHAR(100),
                accuracy FLOAT,
                precision_score FLOAT,
                recall_score FLOAT,
                f1_score FLOAT,
                auc_score FLOAT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)

        # Tabel 3: Riwayat Prediksi
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS riwayat_prediksi (
                id INT AUTO_INCREMENT PRIMARY KEY,
                input_text TEXT,
                processed_text TEXT,
                predicted_label VARCHAR(20),
                probability_negatif FLOAT,
                probability_netral FLOAT,
                probability_positif FLOAT,
                model_used VARCHAR(100),
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)

        conn.commit()
        cursor.close()
        conn.close()
        return True, "Database dan tabel berhasil diinisialisasi."

    except Error as e:
        return False, f"Error koneksi database: {str(e)}"


def save_prediction(input_text, processed_text, predicted_label,
                    prob_negatif, prob_netral, prob_positif, model_used="Best Model"):
    """Simpan hasil prediksi ke tabel riwayat_prediksi."""
    try:
        conn = get_connection()
        if conn is None:
            return False
        cursor = conn.cursor()
        query = """
            INSERT INTO riwayat_prediksi
            (input_text, processed_text, predicted_label,
             probability_negatif, probability_netral, probability_positif, model_used)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
        """
        values = (
            input_text[:1000],
            processed_text[:1000],
            predicted_label,
            float(prob_negatif),
            float(prob_netral),
            float(prob_positif),
            model_used
        )
        cursor.execute(query, values)
        conn.commit()
        cursor.close()
        conn.close()
        return True
    except Error as e:
        return False


def get_prediction_history(limit=10):
    """Ambil riwayat prediksi terakhir dari database."""
    try:
        conn = get_connection()
        if conn is None:
            return []
        cursor = conn.cursor(dictionary=True)
        query = """
            SELECT
                input_text,
                processed_text,
                predicted_label,
                probability_negatif,
                probability_netral,
                probability_positif,
                created_at
            FROM riwayat_prediksi
            ORDER BY created_at DESC
            LIMIT %s
        """
        cursor.execute(query, (limit,))
        rows = cursor.fetchall()
        cursor.close()
        conn.close()
        return rows
    except Error:
        return []


def save_evaluation(model_name, accuracy, precision, recall, f1, auc):
    """Simpan hasil evaluasi model ke tabel hasil_evaluasi."""
    try:
        conn = get_connection()
        if conn is None:
            return False
        cursor = conn.cursor()
        query = """
            INSERT INTO hasil_evaluasi
            (model_name, accuracy, precision_score, recall_score, f1_score, auc_score)
            VALUES (%s, %s, %s, %s, %s, %s)
        """
        cursor.execute(query, (model_name, accuracy, precision, recall, f1, auc))
        conn.commit()
        cursor.close()
        conn.close()
        return True
    except Error:
        return False


def get_best_evaluation():
    """Ambil evaluasi model terbaik (F1 tertinggi) dari run terbaru per model."""
    try:
        conn = get_connection()
        if conn is None:
            return None
        cursor = conn.cursor(dictionary=True)
        query = """
            SELECT h.*
            FROM hasil_evaluasi h
            INNER JOIN (
                SELECT model_name, MAX(id) AS max_id
                FROM hasil_evaluasi
                GROUP BY model_name
            ) latest ON h.model_name = latest.model_name AND h.id = latest.max_id
            ORDER BY h.f1_score DESC
            LIMIT 1
        """
        cursor.execute(query)
        row = cursor.fetchone()
        cursor.close()
        conn.close()
        return row
    except Error:
        return None


def get_all_evaluations():
    """Ambil evaluasi terbaru per model dari database (run terakhir saja)."""
    try:
        conn = get_connection()
        if conn is None:
            return []
        cursor = conn.cursor(dictionary=True)
        query = """
            SELECT h.*
            FROM hasil_evaluasi h
            INNER JOIN (
                SELECT model_name, MAX(id) AS max_id
                FROM hasil_evaluasi
                GROUP BY model_name
            ) latest ON h.model_name = latest.model_name AND h.id = latest.max_id
            ORDER BY FIELD(h.model_name,
                'Regresi Logistik',
                'Regresi Logistik + SMOTE',
                'Regresi Logistik + SMOTE + PSO',
                'SVM',
                'SVM + SMOTE',
                'SVM + SMOTE + PSO',
                'Random Forest',
                'Random Forest + SMOTE',
                'Random Forest + SMOTE + PSO'
            )
        """
        cursor.execute(query)
        rows = cursor.fetchall()
        cursor.close()
        conn.close()
        return rows
    except Error:
        return []

# ============================================================
# CRUD OPERATIONS — riwayat_prediksi
# ============================================================

def get_all_predictions(limit=100, search="", label_filter=""):
    """Ambil semua riwayat prediksi dengan filter opsional."""
    try:
        conn = get_connection()
        if conn is None:
            return []
        cursor = conn.cursor(dictionary=True)
        conditions = []
        params = []
        if search:
            conditions.append("(input_text LIKE %s OR processed_text LIKE %s)")
            params += [f"%{search}%", f"%{search}%"]
        if label_filter:
            conditions.append("predicted_label = %s")
            params.append(label_filter)
        where = ("WHERE " + " AND ".join(conditions)) if conditions else ""
        query = f"""
            SELECT id, input_text, processed_text, predicted_label,
                   probability_negatif, probability_netral, probability_positif,
                   model_used, created_at
            FROM riwayat_prediksi
            {where}
            ORDER BY created_at DESC
            LIMIT %s
        """
        params.append(limit)
        cursor.execute(query, params)
        rows = cursor.fetchall()
        cursor.close(); conn.close()
        return rows
    except Error:
        return []


def get_prediction_by_id(record_id):
    """Ambil satu baris prediksi berdasarkan ID."""
    try:
        conn = get_connection()
        if conn is None:
            return None
        cursor = conn.cursor(dictionary=True)
        cursor.execute("SELECT * FROM riwayat_prediksi WHERE id = %s", (record_id,))
        row = cursor.fetchone()
        cursor.close(); conn.close()
        return row
    except Error:
        return None


def update_prediction(record_id, input_text, predicted_label,
                      prob_neg, prob_net, prob_pos):
    """Update data prediksi berdasarkan ID."""
    try:
        conn = get_connection()
        if conn is None:
            return False, "Koneksi DB gagal"
        cursor = conn.cursor()
        query = """
            UPDATE riwayat_prediksi
            SET input_text = %s,
                predicted_label = %s,
                probability_negatif = %s,
                probability_netral = %s,
                probability_positif = %s
            WHERE id = %s
        """
        cursor.execute(query, (input_text[:1000], predicted_label,
                               float(prob_neg), float(prob_net),
                               float(prob_pos), record_id))
        conn.commit()
        affected = cursor.rowcount
        cursor.close(); conn.close()
        if affected > 0:
            return True, "Data berhasil diperbarui."
        return False, "ID tidak ditemukan."
    except Error as e:
        return False, str(e)


def delete_prediction(record_id):
    """Hapus satu baris prediksi berdasarkan ID."""
    try:
        conn = get_connection()
        if conn is None:
            return False, "Koneksi DB gagal"
        cursor = conn.cursor()
        cursor.execute("DELETE FROM riwayat_prediksi WHERE id = %s", (record_id,))
        conn.commit()
        affected = cursor.rowcount
        cursor.close(); conn.close()
        if affected > 0:
            return True, "Data berhasil dihapus."
        return False, "ID tidak ditemukan."
    except Error as e:
        return False, str(e)


def delete_all_predictions():
    """Hapus seluruh riwayat prediksi."""
    try:
        conn = get_connection()
        if conn is None:
            return False, "Koneksi DB gagal"
        cursor = conn.cursor()
        cursor.execute("DELETE FROM riwayat_prediksi")
        conn.commit()
        n = cursor.rowcount
        cursor.close(); conn.close()
        return True, f"{n} data berhasil dihapus."
    except Error as e:
        return False, str(e)


def create_prediction_manual(input_text, predicted_label,
                              prob_neg, prob_net, prob_pos, model_used="Manual Entry"):
    """Tambahkan data prediksi secara manual (tanpa preprocessing)."""
    try:
        conn = get_connection()
        if conn is None:
            return False, "Koneksi DB gagal"
        cursor = conn.cursor()
        query = """
            INSERT INTO riwayat_prediksi
            (input_text, processed_text, predicted_label,
             probability_negatif, probability_netral, probability_positif, model_used)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
        """
        cursor.execute(query, (input_text[:1000], input_text[:1000],
                               predicted_label, float(prob_neg),
                               float(prob_net), float(prob_pos), model_used))
        conn.commit()
        new_id = cursor.lastrowid
        cursor.close(); conn.close()
        return True, f"Data berhasil ditambahkan (ID: {new_id})."
    except Error as e:
        return False, str(e)


def get_prediction_stats():
    """Statistik ringkas riwayat prediksi."""
    try:
        conn = get_connection()
        if conn is None:
            return {}
        cursor = conn.cursor(dictionary=True)
        cursor.execute("""
            SELECT
                COUNT(*) AS total,
                SUM(predicted_label='Positif') AS positif,
                SUM(predicted_label='Negatif') AS negatif,
                SUM(predicted_label='Netral')  AS netral
            FROM riwayat_prediksi
        """)
        row = cursor.fetchone()
        cursor.close(); conn.close()
        return row or {}
    except Error:
        return {}
