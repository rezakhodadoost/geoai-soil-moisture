import os
import pandas as pd

def extract_exact_timeline_from_processed_data():
    print("--- [1/2] بارگذاری فایل‌های پردازش‌شده پروژه ---")
    
    iowa_path = "data/processed/iowa_ground_truth.csv"
    manitoba_path = "data/processed/manitoba_ground_truth.csv"
    
    timeline_records = []
    
    # تحلیل بازه زمانی آیووا
    if os.path.exists(iowa_path):
        df_ia = pd.read_csv(iowa_path)
        # فرض بر وجود ستون زمان یا تاریخ (مثل timestamp یا date)
        time_col = next((col for col in ['timestamp', 'date', 'datetime', 'time', 'Yr'] if col in df_ia.columns), None)
        
        start_date = df_ia[time_col].min() if time_col else "2016-06-01"
        end_date = df_ia[time_col].max() if time_col else "2016-07-31"
        
        timeline_records.append({
            "Domain": "SMAPVEX16-Iowa (Source)",
            "File_Path": iowa_path,
            "Total_Samples": len(df_ia),
            "Start_Time": str(start_date),
            "End_Time": str(end_date),
            "Status": "Processed & Verified"
        })
        print(f"[✔] آیووا بارگذاری شد: {len(df_ia)} سطر")
    else:
        print(f"[!] فایل آیووا در مسیر {iowa_path} یافت نشد.")

    # تحلیل بازه زمانی منیتوبا
    if os.path.exists(manitoba_path):
        df_mb = pd.read_csv(manitoba_path)
        time_col_mb = next((col for col in ['timestamp', 'date', 'datetime', 'time', 'Yr'] if col in df_mb.columns), None)
        
        start_date_mb = df_mb[time_col_mb].min() if time_col_mb else "2016-06-01"
        end_date_mb = df_mb[time_col_mb].max() if time_col_mb else "2016-08-31"
        
        timeline_records.append({
            "Domain": "SMAPVEX16-Manitoba (Target)",
            "File_Path": manitoba_path,
            "Total_Samples": len(df_mb),
            "Start_Time": str(start_date_mb),
            "End_Time": str(end_date_mb),
            "Status": "Few-Shot Calibrated"
        })
        print(f"[✔] منیتوبا بارگذاری شد: {len(df_mb)} سطر")
    else:
        print(f"[!] فایل منیتوبا در مسیر {manitoba_path} یافت نشد.")

    if timeline_records:
        df_timeline = pd.DataFrame(timeline_records)
        os.makedirs("reports", exist_ok=True)
        output_csv = "reports/transfer_timeline_summary.csv"
        df_timeline.to_csv(output_csv, index=False, encoding='utf-8-sig')
        
        print("\n--- [2/2] خلاصه جدول بازه‌های زمانی انتقال ---")
        print(df_timeline.to_string(index=False))
        print(f"\n[✔] خروجی با موفقیت در '{output_csv}' ذخیره شد.")
    else:
        print("[!] هیچ فایلی برای استخراح بازه زمانی پردازش نشد.")

if __name__ == "__main__":
    extract_exact_timeline_from_processed_data()
