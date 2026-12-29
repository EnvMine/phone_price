import pandas as pd
import numpy as np
df=pd.read_csv("phone_data_engineered.csv")
# print(df.info())
# print(df.columns)
# print(df.shape)
# print(df.isnull().sum())
#missing percentage nikal lo
# missing_percent=(df.isnull().sum()/len(df))*100
# print(missing_percent)

#ab check karo duplicate to nhi ,mtlb same record repeat to nh ho raha hai
# print(df.duplicated().sum())

#numerical column ki statistical summary dekho 
# print(df.describe())
#categorical column ke liye
# print(df.describe(include="str"))
#price ka distribution check krna
import matplotlib.pyplot as plt
import seaborn as sns

# sns.histplot(df["price"], kde=True)
# plt.title("Phone Price Distribution")
# plt.show()

#outlier detection
# sns.boxplot(x=df["price"])
# plt.title("Price Outlier Detection")
# plt.show()

#ab baat krte hai univariate analysis ki ,ek time pe ek feature ki analysis

# sns.histplot(df["ram_gb"],kde=True)
# plt.show()
# sns.histplot(df["storage_gb"],kde=True)
# plt.show()
# sns.boxplot(data=df,x="processor_cores")
# plt.show()

# print(df["processor_clock_ghz"].value_counts())
# print(df["ram_gb"].value_counts())
# print(df["storage_gb"].value_counts())
# print(df["processor_brand"].value_counts())

#ab baat krte hai bivariate analysis ki 
# sns.scatterplot(data=df,x="ram_gb",y="price")
# plt.title("RAM vs price")
# plt.show()

# sns.scatterplot(data=df,x="storage_gb",y="price")
# plt.title("storage vs price")
# plt.show()

# sns.scatterplot(data=df,x="processor_clock_ghz",y="price")
# plt.title("speed vs price")
# plt.show()

# sns.scatterplot(data=df,x="processor_brand",y="price")
# plt.title("speed vs price")
# plt.show()

# sns.scatterplot(data=df,x="has_5g",y="price")
# plt.title("internet vs price")
# plt.show()

# sns.scatterplot(data=df,x="os_version",y="price")
# plt.title("os vs price")
# plt.show()

# numeric_df = df.select_dtypes(include="number")

# corr = numeric_df.corr()

# sns.heatmap(
#     corr,
#     annot=True,
#     cmap="coolwarm"
# )

# plt.title("Correlation Heatmap")
# plt.show()

#ram_gb, storage_gb, processor_clock_ghz, display_ppi_approx, 
# display_size_in, rear_camera_mp, front_camera_mp, battery_mah, 
# brand, processor_brand, has_5g, has_nfc, fast_charging_mentioned
print(df["ram_gb"].value_counts())
print(df["ram_gb"].isnull().sum())
print("______")
print(df["storage_gb"].value_counts())
print(df["storage_gb"].isnull().sum())
print("______")
print(df["processor_clock_ghz"].value_counts())
print(df["processor_clock_ghz"].isnull().sum())
print("______")
print(df["display_ppi_approx"].value_counts())
print(df["display_ppi_approx"].isnull().sum())
print("______")
print(df["display_size_in"].value_counts())
print(df["display_size_in"].isnull().sum())
print("______")
print(df["rear_camera_mp"].value_counts())
print(df["rear_camera_mp"].isnull().sum())
print("______")
print(df["front_camera_mp"].value_counts())
print(df["front_camera_mp"].isnull().sum())
print("______")
print(df["battery_mah"].value_counts())
print(df["battery_mah"].isnull().sum())
print("______")
print(df["brand"].value_counts())
print(df["brand"].isnull().sum())
print("______")
print(df["processor_brand"].value_counts())
print(df["processor_brand"].isnull().sum())
print("______")
print(df["has_5g"].value_counts())
print(df["has_5g"].isnull().sum())
print("______")
print(df["has_nfc"].value_counts())
print(df["has_nfc"].isnull().sum())
print("______")
print(df["fast_charging_mentioned"].value_counts())
print(df["fast_charging_mentionedc"].isnull().sum())