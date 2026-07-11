import sqlite3
import os

DB_PATH = "/root/autodl-tmp/seg-rag/data/db/segrag.sqlite3"

def main():
    if not os.path.exists(DB_PATH):
        print(f"❌ 数据库文件不存在: {DB_PATH}")
        return

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = [row[0] for row in cursor.fetchall()]
    print("=" * 80)
    print(f"📂 数据库路径: {DB_PATH}")
    print(f"📋 表: {tables}")
    print("=" * 80)

    # 各表记录数
    print("\n📊 各表记录数:")
    print("-" * 80)
    for table in tables:
        cursor.execute(f"SELECT COUNT(*) FROM {table};")
        count = cursor.fetchone()[0]
        print(f"   {table:<30s} → {count} 条记录")
    print("-" * 80)

    # ============================
    # images 表 - 完整输出，不截断
    # ============================
    if "images" in tables:
        cursor.execute("SELECT COUNT(*) FROM images;")
        total = cursor.fetchone()[0]
        print(f"\n🖼️  Images 表 (共 {total} 条):")
        print("-" * 80)

        cursor.execute("PRAGMA table_info(images);")
        columns = [col[1] for col in cursor.fetchall()]
        print(f"   字段: {columns}")
        print("-" * 80)

        limit = min(total, 20)
        cursor.execute(f"SELECT * FROM images LIMIT {limit};")
        for i, row in enumerate(cursor.fetchall(), 1):
            print(f"\n   [{i}/{total}]")
            for k in columns:
                print(f"      {k}: {row[k]}")

        if total > 20:
            print(f"\n   ... 还有 {total - 20} 条未显示")
        print("-" * 80)

    # ============================
    # regions 表 - 完整输出，不截断
    # ============================
    if "regions" in tables:
        cursor.execute("SELECT COUNT(*) FROM regions;")
        total = cursor.fetchone()[0]
        print(f"\n🏷️  Regions 表 (共 {total} 条):")
        print("-" * 80)

        cursor.execute("PRAGMA table_info(regions);")
        columns = [col[1] for col in cursor.fetchall()]
        print(f"   字段: {columns}")
        print("-" * 80)

        limit = min(total, 50)
        cursor.execute(f"SELECT * FROM regions LIMIT {limit};")
        for i, row in enumerate(cursor.fetchall(), 1):
            print(f"\n   [{i}/{total}]")
            for k in columns:
                print(f"      {k}: {row[k]}")

        if total > 20:
            print(f"\n   ... 还有 {total - 20} 条未显示")
        print("-" * 80)

    # ============================
    # ChromaDB 向量库
    # ============================
    chroma_path = "/root/autodl-tmp/seg-rag/data/chroma"
    if os.path.exists(chroma_path):
        print(f"\n🗃️  ChromaDB 向量库: {chroma_path}")
        for root, dirs, files in os.walk(chroma_path):
            for f in files:
                fpath = os.path.join(root, f)
                fsize = os.path.getsize(fpath)
                print(f"   📄 {fpath} ({fsize:,} bytes)")
    else:
        print(f"\n⚠️  ChromaDB 目录不存在: {chroma_path}")

    conn.close()
    print("\n✅ 检查完毕。")

if __name__ == "__main__":
    main()