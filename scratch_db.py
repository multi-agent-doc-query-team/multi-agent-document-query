import psycopg

def main():
    try:
        conn = psycopg.connect('postgresql://app_user:app_password@192.168.2.81:5499/document_query')
        rows = conn.execute("SELECT ce.status, cc.canonical_chunk_id, length(cc.normalized_text), cc.normalized_text FROM chunk_embeddings ce JOIN canonical_chunks cc ON cc.canonical_chunk_id = ce.canonical_chunk_id JOIN unit_chunks uc ON uc.canonical_chunk_id = cc.canonical_chunk_id JOIN source_units su ON su.source_unit_id = uc.source_unit_id JOIN document_units du ON du.source_unit_id = su.source_unit_id JOIN user_files uf ON uf.canonical_document_id = du.canonical_document_id WHERE uf.original_filename LIKE '%las%'").fetchall()
        for r in rows[:1]:
            print(f"Length: {r[2]}")
            print("Content:", r[3][:1000])
        conn.close()
    except Exception as e:
        print(f"Error: {e}")

if __name__ == '__main__':
    main()
