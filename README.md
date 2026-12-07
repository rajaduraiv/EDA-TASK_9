# EDA Task 9 – Exploratory Data Analysis

## Overview
This README documents the uploaded EDA Task 9 notebook. It includes the notebook's code cells and saved outputs, including tables and chart images.

## Notebook Code and Outputs

The code and outputs below are reproduced from the uploaded notebook. Notebook markdown explanations are retained where present.


### Code Cell 1

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import warnings
warnings.filterwarnings('ignore')
```

**Output:** No saved output for this cell.


### Code Cell 2

```python
df = pd.read_csv("/content/kc_house_data.csv")
```

**Output:** No saved output for this cell.


### Code Cell 3

```python
print("First 5 Records:")
display(df.head())

print("Last 5 Records:")
display(df.tail())

print("Dataset Shape:", df.shape)

print("Column Names:")
print(df.columns)

df.info()
```

**Output**

```text
First 5 Records:

           id             date     price  bedrooms  bathrooms  sqft_living  \
0  7129300520  20141013T000000  221900.0         3       1.00         1180   
1  6414100192  20141209T000000  538000.0         3       2.25         2570   
2  5631500400  20150225T000000  180000.0         2       1.00          770   
3  2487200875  20141209T000000  604000.0         4       3.00         1960   
4  1954400510  20150218T000000  510000.0         3       2.00         1680   

   sqft_lot  floors  waterfront  view  ...  grade  sqft_above  sqft_basement  \
0      5650     1.0           0     0  ...      7        1180              0   
1      7242     2.0           0     0  ...      7        2170            400   
2     10000     1.0           0     0  ...      6         770              0   
3      5000     1.0           0     0  ...      7        1050            910   
4      8080     1.0           0     0  ...      8        1680              0   

   yr_built  yr_renovated  zipcode      lat     long  sqft_living15  \
0      1955             0    98178  47.5112 -122.257           1340   
1      1951          1991    98125  47.7210 -122.319           1690   
2      1933             0    98028  47.7379 -122.233           2720   
3      1965             0    98136  47.5208 -122.393           1360   
4      1987             0    98074  47.6168 -122.045           1800   

   sqft_lot15  
0        5650  
1        7639  
2        8062  
3        5000  
4        7503  

[5 rows x 21 columns]

Last 5 Records:

               id             date     price  bedrooms  bathrooms  \
21608   263000018  20140521T000000  360000.0         3       2.50   
21609  6600060120  20150223T000000  400000.0         4       2.50   
21610  1523300141  20140623T000000  402101.0         2       0.75   
21611   291310100  20150116T000000  400000.0         3       2.50   
21612  1523300157  20141015T000000  325000.0         2       0.75   

       sqft_living  sqft_lot  floors  waterfront  view  ...  grade  \
21608         1530      1131     3.0           0     0  ...      8   
21609         2310      5813     2.0           0     0  ...      8   
21610         1020      1350     2.0           0     0  ...      7   
21611         1600      2388     2.0           0     0  ...      8   
21612         1020      1076     2.0           0     0  ...      7   

       sqft_above  sqft_basement  yr_built  yr_renovated  zipcode      lat  \
21608        1530              0      2009             0    98103  47.6993   
21609        2310              0      2014             0    98146  47.5107   
21610        1020              0      2009             0    98144  47.5944   
21611        1600              0      2004             0    98027  47.5345   
21612        1020              0      2008             0    98144  47.5941   

          long  sqft_living15  sqft_lot15  
21608 -122.346           1530        1509  
21609 -122.362           1830        7200  
21610 -122.299           1020        2007  
21611 -122.069           1410        1287  
21612 -122.299           1020        1357  

[5 rows x 21 columns]

Dataset Shape: (21613, 21)
Column Names:
Index(['id', 'date', 'price', 'bedrooms', 'bathrooms', 'sqft_living',
       'sqft_lot', 'floors', 'waterfront', 'view', 'condition', 'grade',
       'sqft_above', 'sqft_basement', 'yr_built', 'yr_renovated', 'zipcode',
       'lat', 'long', 'sqft_living15', 'sqft_lot15'],
      dtype='object')
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 21613 entries, 0 to 21612
Data columns (total 21 columns):
 #   Column         Non-Null Count  Dtype  
---  ------         --------------  -----  
 0   id             21613 non-null  int64  
 1   date           21613 non-null  object 
 2   price          21613 non-null  float64
 3   bedrooms       21613 non-null  int64  
 4   bathrooms      21613 non-null  float64
 5   sqft_living    21613 non-null  int64  
 6   sqft_lot       21613 non-null  int64  
 7   floors         21613 non-null  float64
 8   waterfront     21613 non-null  int64  
 9   view           21613 non-null  int64  
 10  condition      21613 non-null  int64  
 11  grade          21613 non-null  int64  
 12  sqft_above     21613 non-null  int64  
 13  sqft_basement  21613 non-null  int64  
 14  yr_built       21613 non-null  int64  
 15  yr_renovated   21613 non-null  int64  
 16  zipcode        21613 non-null  int64  
 17  lat            21613 non-null  float64
 18  long           21613 non-null  float64
 19  sqft_living15  21613 non-null  int64  
 20  sqft_lot15     21613 non-null  int64  
dtypes: float64(5), int64(15), object(1)
memory usage: 3.5+ MB
```


### Code Cell 4

```python
print(df.dtypes)

print("Missing Values:")
print(df.isnull().sum())

print("Missing Value Percentage:")
print((df.isnull().sum() / len(df)) * 100)

display(df.describe())

print("Duplicate Records:", df.duplicated().sum())
```

**Output**

```text
id                 int64
date              object
price            float64
bedrooms           int64
bathrooms        float64
sqft_living        int64
sqft_lot           int64
floors           float64
waterfront         int64
view               int64
condition          int64
grade              int64
sqft_above         int64
sqft_basement      int64
yr_built           int64
yr_renovated       int64
zipcode            int64
lat              float64
long             float64
sqft_living15      int64
sqft_lot15         int64
dtype: object
Missing Values:
id               0
date             0
price            0
bedrooms         0
bathrooms        0
sqft_living      0
sqft_lot         0
floors           0
waterfront       0
view             0
condition        0
grade            0
sqft_above       0
sqft_basement    0
yr_built         0
yr_renovated     0
zipcode          0
lat              0
long             0
sqft_living15    0
sqft_lot15       0
dtype: int64
Missing Value Percentage:
id               0.0
date             0.0
price            0.0
bedrooms         0.0
bathrooms        0.0
sqft_living      0.0
sqft_lot         0.0
floors           0.0
waterfront       0.0
view             0.0
condition        0.0
grade            0.0
sqft_above       0.0
sqft_basement    0.0
yr_built         0.0
yr_renovated     0.0
zipcode          0.0
lat              0.0
long             0.0
sqft_living15    0.0
sqft_lot15       0.0
dtype: float64

                 id         price      bedrooms     bathrooms   sqft_living  \
count  2.161300e+04  2.161300e+04  21613.000000  21613.000000  21613.000000   
mean   4.580302e+09  5.400881e+05      3.370842      2.114757   2079.899736   
std    2.876566e+09  3.671272e+05      0.930062      0.770163    918.440897   
min    1.000102e+06  7.500000e+04      0.000000      0.000000    290.000000   
25%    2.123049e+09  3.219500e+05      3.000000      1.750000   1427.000000   
50%    3.904930e+09  4.500000e+05      3.000000      2.250000   1910.000000   
75%    7.308900e+09  6.450000e+05      4.000000      2.500000   2550.000000   
max    9.900000e+09  7.700000e+06     33.000000      8.000000  13540.000000   

           sqft_lot        floors    waterfront          view     condition  \
count  2.161300e+04  21613.000000  21613.000000  21613.000000  21613.000000   
mean   1.510697e+04      1.494309      0.007542      0.234303      3.409430   
std    4.142051e+04      0.539989      0.086517      0.766318      0.650743   
min    5.200000e+02      1.000000      0.000000      0.000000      1.000000   
25%    5.040000e+03      1.000000      0.000000      0.000000      3.000000   
50%    7.618000e+03      1.500000      0.000000      0.000000      3.000000   
75%    1.068800e+04      2.000000      0.000000      0.000000      4.000000   
max    1.651359e+06      3.500000      1.000000      4.000000      5.000000   

              grade    sqft_above  sqft_basement      yr_built  yr_renovated  \
count  21613.000000  21613.000000   21613.000000  21613.000000  21613.000000   
mean       7.656873   1788.390691     291.509045   1971.005136     84.402258   
std        1.175459    828.090978     442.575043     29.373411    401.679240   
min        1.000000    290.000000       0.000000   1900.000000      0.000000   
25%        7.000000   1190.000000       0.000000   1951.000000      0.000000   
50%        7.000000   1560.000000       0.000000   1975.000000      0.000000   
75%        8.000000   2210.000000     560.000000   1997.000000      0.000000   
max       13.000000   9410.000000    4820.000000   2015.000000   2015.000000   

            zipcode           lat          long  sqft_living15     sqft_lot15  
count  21613.000000  21613.000000  21613.000000   21613.000000   21613.000000  
mean   98077.939805     47.560053   -122.213896    1986.552492   12768.455652  
std       53.505026      0.138564      0.140828     685.391304   27304.179631  
min    98001.000000     47.155900   -122.519000     399.000000     651.000000  
25%    98033.000000     47.471000   -122.328000    1490.000000    5100.000000  
50%    98065.000000     47.571800   -122.230000    1840.000000    7620.000000  
75%    98118.000000     47.678000   -122.125000    2360.000000   10083.000000  
max    98199.000000     47.777600   -121.315000    6210.000000  871200.000000

Duplicate Records: 0
```


### Code Cell 5

```python
df.dropna(how='all', inplace=True)

print(df.isnull().sum())

df['bedrooms'] = df['bedrooms'].fillna(df['bedrooms'].median())
df['bathrooms'] = df['bathrooms'].fillna(df['bathrooms'].median())

df['sqft_living'] = df['sqft_living'].fillna(df['sqft_living'].median())
df['sqft_lot'] = df['sqft_lot'].fillna(df['sqft_lot'].median())

df['floors'] = df['floors'].fillna(df['floors'].median())

df['waterfront'] = df['waterfront'].fillna(df['waterfront'].mode()[0])
df['view'] = df['view'].fillna(df['view'].mode()[0])

df['price'] = df['price'].fillna(df['price'].median())
```

**Output**

```text
id               0
date             0
price            0
bedrooms         0
bathrooms        0
sqft_living      0
sqft_lot         0
floors           0
waterfront       0
view             0
condition        0
grade            0
sqft_above       0
sqft_basement    0
yr_built         0
yr_renovated     0
zipcode          0
lat              0
long             0
sqft_living15    0
sqft_lot15       0
dtype: int64
```


### Code Cell 6

```python
print("Zero Bedrooms:", (df['bedrooms'] == 0).sum())
print("Zero Bathrooms:", (df['bathrooms'] == 0).sum())

df.loc[df['bedrooms'] == 0, 'bedrooms'] = np.nan
df.loc[df['bathrooms'] == 0, 'bathrooms'] = np.nan

df['bedrooms'] = df['bedrooms'].fillna(df['bedrooms'].median())
df['bathrooms'] = df['bathrooms'].fillna(df['bathrooms'].median())
```

**Output**

```text
Zero Bedrooms: 13
Zero Bathrooms: 10
```


### Code Cell 7

```python
df.drop_duplicates(inplace=True)

print("Dataset Shape After Cleaning:", df.shape)
```

**Output**

```text
Dataset Shape After Cleaning: (21613, 21)
```


### Code Cell 8

```python
df['date'] = pd.to_datetime(df['date'], errors='coerce')

df['sale_year'] = df['date'].dt.year

df['sale_month'] = df['date'].dt.month

display(df[['date', 'sale_year', 'sale_month']].head())
```

**Output**

```text
        date  sale_year  sale_month
0 2014-10-13       2014          10
1 2014-12-09       2014          12
2 2015-02-25       2015           2
3 2014-12-09       2014          12
4 2015-02-18       2015           2
```


### Code Cell 9

```python
df['house_age'] = df['sale_year'] - df['yr_built']

df['renovation_age'] = np.where(
    df['yr_renovated'] > 0,
    df['sale_year'] - df['yr_renovated'],
    np.nan
)

display(df[['sale_year', 'yr_built',
            'yr_renovated', 'house_age',
            'renovation_age']].head())
```

**Output**

```text
   sale_year  yr_built  yr_renovated  house_age  renovation_age
0       2014      1955             0         59             NaN
1       2014      1951          1991         63            23.0
2       2015      1933             0         82             NaN
3       2014      1965             0         49             NaN
4       2015      1987             0         28             NaN
```


### Code Cell 10

```python
df['house_age'] = df['sale_year'] - df['yr_built']

df['renovation_age'] = np.where(
    df['yr_renovated'] > 0,
    df['sale_year'] - df['yr_renovated'],
    np.nan
)

display(df[['sale_year', 'yr_built',
            'yr_renovated', 'house_age',
            'renovation_age']].head())
```

**Output**

```text
   sale_year  yr_built  yr_renovated  house_age  renovation_age
0       2014      1955             0         59             NaN
1       2014      1951          1991         63            23.0
2       2015      1933             0         82             NaN
3       2014      1965             0         49             NaN
4       2015      1987             0         28             NaN
```


### Code Cell 11

```python
df['price_per_sqft_living'] = (
    df['price'] / df['sqft_living'].replace(0, np.nan)
)

df['price_per_sqft_lot'] = (
    df['price'] / df['sqft_lot'].replace(0, np.nan)
)

display(df[['price', 'sqft_living', 'sqft_lot',
            'price_per_sqft_living',
            'price_per_sqft_lot']].head())
```

**Output**

```text
      price  sqft_living  sqft_lot  price_per_sqft_living  price_per_sqft_lot
0  221900.0         1180      5650             188.050847           39.274336
1  538000.0         2570      7242             209.338521           74.288870
2  180000.0          770     10000             233.766234           18.000000
3  604000.0         1960      5000             308.163265          120.800000
4  510000.0         1680      8080             303.571429           63.118812
```


## Notes
- Outputs are those saved in the notebook when it was uploaded.
- Cells without saved output are marked accordingly.
- Run the notebook in Jupyter Notebook or Google Colab to regenerate outputs.

