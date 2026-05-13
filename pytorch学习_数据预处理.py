import os
import pandas as pd
import torch

os.makedirs(os.path.join('..', 'data'), exist_ok=True)
data_file = os.path.join('..', 'data', 'house_tiny.csv')
with open(data_file, 'w') as f:
    f.write('NumRooms,Alley,Price\n')  # 列名
    f.write('NA,Pave,127500\n')  # 每行表示一个数据样本
    f.write('2,NA,106000\n')
    f.write('4,NA,178100\n')
    f.write('NA,NA,140000\n')


data = pd.read_csv(data_file)
#print(data)
'''   NumRooms Alley   Price
0       NaN  Pave  127500
1       2.0   NaN  106000
2       4.0   NaN  178100
3       NaN   NaN  140000'''

inputs, outputs = data.iloc[:, 0:2], data.iloc[:, 2]
#inputs = inputs.fillna(0)
'''   NumRooms Alley
0       0.0  Pave
1       2.0     0
2       4.0     0
3       0.0     0'''

#print(data.Alley)#相当于自动建立了列索引，每个列都相当于一个列表
'''0    Pave
1     NaN
2     NaN
3     NaN'''

#print(data.Alley[0])
'''Pave'''

inputs.NumRooms = inputs.NumRooms.fillna(inputs.NumRooms.mean())
#print(inputs)
'''   NumRooms Alley
0       3.0  Pave
1       2.0   NaN
2       4.0   NaN
3       3.0   NaN'''
'''对于inputs中的类别值或离散值，我们将“NaN”视为一个类别。
 由于“巷子类型”（“Alley”）列只接受两种类型的类别值“Pave”和“NaN”，
 pandas可以自动将此列转换为两列“Alley_Pave”和“Alley_nan”。 
 巷子类型为“Pave”的行会将“Alley_Pave”的值设置为1，“Alley_nan”的值设置为0。
  缺少巷子类型的行会将“Alley_Pave”和“Alley_nan”分别设置为0和1。'''
inputs = pd.get_dummies(inputs, dummy_na=True)
print(inputs)
#转成numpy类型
x = inputs.to_numpy(dtype=float)
#转成张量类型
X = torch.tensor(inputs.to_numpy(dtype=float))
y = torch.tensor(outputs.to_numpy(dtype=float))
