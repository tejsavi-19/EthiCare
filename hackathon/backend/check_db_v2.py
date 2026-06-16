import pymysql

MYSQL_USER = "root"
MYSQL_PASSWORD = "tejasvi123"
MYSQL_HOST = "localhost"
MYSQL_DB = "infant_pain"

def check_db():
    print(f"Connecting to MySQL as {MYSQL_USER}...")
    try:
        conn = pymysql.connect(
            host=MYSQL_HOST,
            user=MYSQL_USER,
            password=MYSQL_PASSWORD
        )
        cursor = conn.cursor()
        cursor.execute(f"CREATE DATABASE IF NOT EXISTS {MYSQL_DB}")
        print(f"Database '{MYSQL_DB}' confirmed/created.")
        conn.select_db(MYSQL_DB)
        print("Successfully connected to the database!")
        cursor.close()
        conn.close()
        return True
    except Exception as e:
        print(f"Error: {e}")
        return False

if __name__ == "__main__":
    check_db()
