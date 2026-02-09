# """
# Explore MindBigData ImageNet Dataset - Quick Summary
# """

# import pandas as pd
# from pathlib import Path

# def explore_dataset():
#     print("="*60)
#     print("📊 MindBigData 2022 ImageNet - Quick Summary")
#     print("="*60)
    
#     splits = {'train': 'train.csv', 'test': 'test.csv'}
    
#     try:
#         print("\n📥 Loading 2 rows...")
#         df = pd.read_csv(
#             "hf://datasets/DavidVivancos/MindBigData2022_Imagenet_IN/" + splits["train"],
#             nrows=2
#         )
#         print("✓ Loaded!\n")
#     except Exception as e:
#         print(f"❌ Error: {e}")
#         return
    
#     all_columns = list(df.columns)
    
#     # Categorize columns properly
#     eeg_channels = ['AF3', 'AF4', 'T7', 'T8', 'PZ']
    
#     eeg_cols = [c for c in all_columns if any(c.startswith(ch + '-') for ch in eeg_channels)]
#     image_cols = [c for c in all_columns if c.startswith('image_')]
#     label_cols = [c for c in all_columns if c.startswith('label_name_')]
#     other_cols = [c for c in all_columns if c not in eeg_cols and c not in image_cols and c not in label_cols]
    
#     # Count EEG timepoints per channel
#     eeg_per_channel = {}
#     for ch in eeg_channels:
#         ch_cols = [c for c in eeg_cols if c.startswith(ch + '-')]
#         eeg_per_channel[ch] = len(ch_cols)
    
#     # ==========================================
#     # CLEAN SUMMARY
#     # ==========================================
#     print("="*60)
#     print("📋 DATASET STRUCTURE")
#     print("="*60)
#     print(f"  Total Columns:       {len(all_columns)}")
#     print(f"  EEG Columns:         {len(eeg_cols)}")
#     print(f"  Image Columns:       {len(image_cols)}")
#     print(f"  Label Name Columns:  {len(label_cols)}")
#     print(f"  Other Columns:       {len(other_cols)}")
    
#     print(f"\n{'='*60}")
#     print("🧠 EEG DATA")
#     print("="*60)
#     print(f"  EEG Channels:        {len(eeg_channels)} ({', '.join(eeg_channels)})")
#     for ch, count in eeg_per_channel.items():
#         print(f"    {ch}: {count} timepoints")
#     total_tp = list(eeg_per_channel.values())[0] if eeg_per_channel else 0
#     print(f"  Timepoints/channel:  {total_tp}")
#     print(f"  Sampling Rate:       128 Hz")
#     print(f"  Duration:            {total_tp/128:.2f} seconds")
    
#     # Sample EEG values
#     print(f"\n  Sample EEG values (AF3, first 5 timepoints):")
#     for i in range(5):
#         col = f'AF3-{i}'
#         if col in df.columns:
#             print(f"    {col}: {df.iloc[0][col]:.4f}")
    
#     print(f"\n{'='*60}")
#     print("🖼️  IMAGE DATA")
#     print("="*60)
#     r_cols = [c for c in image_cols if c.endswith('_r')]
#     g_cols = [c for c in image_cols if c.endswith('_g')]
#     b_cols = [c for c in image_cols if c.endswith('_b')]
#     print(f"  Total pixel columns: {len(image_cols)}")
#     print(f"  R/G/B channels:     {len(r_cols)} / {len(g_cols)} / {len(b_cols)}")
    
#     if r_cols:
#         xs, ys = [], []
#         for c in r_cols:
#             parts = c.replace('image_x', '').replace('_r', '').split('_y')
#             if len(parts) == 2:
#                 xs.append(int(parts[0]))
#                 ys.append(int(parts[1]))
#         if xs and ys:
#             print(f"  Image Size:          {max(xs)+1} x {max(ys)+1} pixels (RGB)")
    
#     # Sample image values
#     print(f"\n  Sample pixel values (first 3):")
#     for col in image_cols[:3]:
#         print(f"    {col}: {df.iloc[0][col]}")
    
#     print(f"\n{'='*60}")
#     print("🏷️  LABEL / CATEGORY")
#     print("="*60)
#     if 'label_category' in df.columns:
#         print(f"  Row 1 category: {df.iloc[0]['label_category']}")
#         print(f"  Row 2 category: {df.iloc[1]['label_category']}")
    
#     # Find which label_name columns are True/1 for row 1
#     active_labels_r1 = [c.replace('label_name_', '') for c in label_cols if df.iloc[0][c] == 1]
#     active_labels_r2 = [c.replace('label_name_', '') for c in label_cols if df.iloc[1][c] == 1]
#     print(f"  Row 1 label names: {', '.join(active_labels_r1[:5]) if active_labels_r1 else 'checking...'}")
#     print(f"  Row 2 label names: {', '.join(active_labels_r2[:5]) if active_labels_r2 else 'checking...'}")
#     print(f"  Total categories:  {len(label_cols)} label columns")
    
#     print(f"\n{'='*60}")
#     print("📊 OTHER COLUMNS")
#     print("="*60)
#     for col in other_cols:
#         val = df.iloc[0][col]
#         val_str = str(val)
#         if len(val_str) > 50:
#             val_str = val_str[:50] + "..."
#         print(f"  {col}: {val_str}")
    
#     # ==========================================
#     # PPT SUMMARY TABLE
#     # ==========================================
#     print(f"\n{'='*60}")
#     print("📊 SUMMARY TABLE FOR PPT")
#     print("="*60)
#     print(f"""
#     ┌────────────────────────────────────────────────┐
#     │   MindBigData 2022 ImageNet (IN) Dataset       │
#     ├────────────────────┬───────────────────────────┤
#     │ Total Columns      │ {len(all_columns):<25} │
#     │ EEG Channels       │ {len(eeg_channels)} (AF3,AF4,T7,T8,PZ)     │
#     │ Timepoints/Channel │ {total_tp:<25} │
#     │ EEG Duration       │ {total_tp/128:.2f} seconds{' '*15} │
#     │ Sampling Rate      │ 128 Hz{' '*19} │
#     │ Image Size         │ 150 x 150 RGB{' '*12} │
#     │ Image Columns      │ {len(image_cols)} (R+G+B){' '*12} │
#     │ Label Categories   │ {len(label_cols):<25} │
#     │ Recording Device   │ Emotiv EPOC+{' '*13} │
#     └────────────────────┴───────────────────────────┘
#     """)
    
#     return df


# if __name__ == "__main__":
#     # Quick row count check
#     import pandas as pd
    
#     splits = {'train': 'train.csv', 'test': 'test.csv'}
#     for split_name, split_file in splits.items():
#         try:
#             df_full = pd.read_csv(
#                 "hf://datasets/DavidVivancos/MindBigData2022_Imagenet_IN/" + split_file,
#                 usecols=[0]  # Load only 1 column to count rows fast
#             )
#             print(f"📊 {split_name} split: {len(df_full)} rows")
#         except Exception as e:
#             print(f"❌ {split_name}: {e}")
    
#     df = explore_dataset()

"""
Print 10 rows of sample data in PPT-friendly format
"""

import pandas as pd

def sample_data():
    print("📥 Loading 10 rows...")
    df = pd.read_csv(
        "hf://datasets/DavidVivancos/MindBigData2022_Imagenet_IN/train.csv",
        nrows=10
    )
    print("✓ Loaded!\n")
    
    all_columns = list(df.columns)
    label_cols = [c for c in all_columns if c.startswith('label_name_')]
    
    # Build simplified table
    print("="*120)
    print("📋 SAMPLE DATA (10 Rows) - Copy this to PPT")
    print("="*120)
    
    # Header
    print(f"{'Row':<5} | {'Category':<12} | {'Label':<20} | {'AF3[0]':<10} | {'AF4[0]':<10} | {'T7[0]':<10} | {'T8[0]':<10} | {'PZ[0]':<10} | {'Pixel(0,0) RGB':<18}")
    print("-"*120)
    
    for i in range(10):
        # Category
        cat = str(df.iloc[i]['label_category']) if 'label_category' in df.columns else 'N/A'
        
        # Find label name (first active one-hot column)
        active = [c.replace('label_name_', '') for c in label_cols if df.iloc[i][c] == 1]
        label = active[0] if active else 'N/A'
        if len(label) > 18:
            label = label[:15] + "..."
        
        # EEG first value from each channel
        af3 = f"{df.iloc[i]['AF3-0']:.1f}" if 'AF3-0' in df.columns else '-'
        af4 = f"{df.iloc[i]['AF4-0']:.1f}" if 'AF4-0' in df.columns else '-'
        t7  = f"{df.iloc[i]['T7-0']:.1f}"  if 'T7-0'  in df.columns else '-'
        t8  = f"{df.iloc[i]['T8-0']:.1f}"  if 'T8-0'  in df.columns else '-'
        pz  = f"{df.iloc[i]['PZ-0']:.1f}"  if 'PZ-0'  in df.columns else '-'
        
        # First pixel RGB
        r = int(df.iloc[i]['image_x0_y0_r']) if 'image_x0_y0_r' in df.columns else 0
        g = int(df.iloc[i]['image_x0_y0_g']) if 'image_x0_y0_g' in df.columns else 0
        b = int(df.iloc[i]['image_x0_y0_b']) if 'image_x0_y0_b' in df.columns else 0
        pixel = f"({r},{g},{b})"
        
        print(f"{i+1:<5} | {cat:<12} | {label:<20} | {af3:<10} | {af4:<10} | {t7:<10} | {t8:<10} | {pz:<10} | {pixel:<18}")
    
    print("-"*120)
    print(f"\nNote: Each row has 70,477 columns total. Showing: Category + Label + 1st EEG value/channel + 1st pixel RGB")
    print(f"      Full EEG = 5 channels × 384 timepoints | Full Image = 150×150×3 RGB values")


if __name__ == "__main__":
    sample_data()