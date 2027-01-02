#to verify the chunks count equal to rows in DB and preview top k rows
import os
import psycopg
from dotenv import load_dotenv
from pathlib import Path
load_dotenv()
data_dir=Path(__file__).resolve().parent/"data"
for csv_path in data_dir.glob("*.csv"):
    print(csv_path.name)
    source = csv_path.name 
    with psycopg.connect(os.getenv("DATABASE_URL")) as conn:
        #count row
        count=conn.execute("SELECT COUNT(*) FROM chunks WHERE source = %s",(source,)).fetchone()[0] # fetchone() returns a tuple like (14,), so [0] pulls out the number
        print(f"Rows stored: {count}") # should equal len(chunks)
    
        #preview row
        preview=conn.execute("SELECT chunk_index,LEFT(content,60),source_type,vector_dims(embedding) "
            "FROM chunks WHERE source=%s ORDER BY chunk_index LIMIT 5",(source,),).fetchall()     # a list of tuples, one per row
        for row in preview:
            print(row)        # expect (0, '1. Why JWT? The problem...', 'csv', 768)
     
for pdf_path in data_dir.glob("*.pdf"):
    print(pdf_path.name)
    source = pdf_path.name
    with psycopg.connect(os.getenv("DATABASE_URL")) as conn:
        #count row
        count=conn.execute("SELECT COUNT(*) FROM chunks WHERE source = %s",(source,)).fetchone()[0] # fetchone() returns a tuple like (14,), so [0] pulls out the number
        print(f"Rows stored: {count}") # should equal len(chunks)

        #preview row
        preview=conn.execute("SELECT chunk_index,LEFT(content,60),source_type,vector_dims(embedding) "
                         "FROM chunks WHERE source=%s ORDER BY chunk_index LIMIT 5",(source,),).fetchall()     # a list of tuples, one per row
        for row in preview:
            print(row)        # expect (0, '1. Why JWT? The problem...', 'pdf', 768)
