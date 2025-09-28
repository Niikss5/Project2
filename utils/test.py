import os
import pandas as pd
from sklearn.model_selection import train_test_split

# loads our full dataset
data_path = r"D:\Zidio\AFFD\data\creditcard.csv"
data = pd.read_csv(data_path)

# check if the 'Class' column exists logic
if 'Class' not in data.columns:
    raise ValueError("The dataset must contain a 'Class' column for stratification.")

# stratified split to preserve class balance
train_df, test_df = train_test_split(
    data, test_size=0.2, random_state=42, stratify=data['Class']
)

# ensure the output folder exists
output_folder = r"D:\Zidio\AFFD\data"
os.makedirs(output_folder, exist_ok=True)

# save train and test datasets
train_file = os.path.join(output_folder, "creditcard_train.csv")
test_file = os.path.join(output_folder, "creditcard_test.csv")

train_df.to_csv(train_file, index=False)
test_df.to_csv(test_file, index=False)

print("Train dataset saved as creditcard_train.csv, shape:", train_df.shape)
print("Test dataset saved as creditcard_test.csv, shape:", test_df.shape)


# save a smaller test sample for quick testing

sample_file = os.path.join(output_folder, "creditcard_test_sample.csv")
sample_size = min(200, len(test_df))  # max 200 rows or full test set if smaller

# check if the test is not empty before sampling
if sample_size > 0:
    test_sample = test_df.sample(n=sample_size, random_state=42)
    test_sample.to_csv(sample_file, index=False)
    print(f"Sample test dataset saved as creditcard_test_sample.csv, shape: {test_sample.shape}")
else:
    print("No samples to save from the test dataset.")
