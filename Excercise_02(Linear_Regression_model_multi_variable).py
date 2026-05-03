#!/usr/bin/env python
# coding: utf-8

# In[1]:


# Imporing all the essential libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn import linear_model


# In[2]:


# Loading data from csv to pandas dataframe
df = pd.read_csv('D:\TuteDude\DHAVAL_PATEL_(Code_Basics)\Linear_Regression_Multi_variable\Exercise\hiring.csv')
df.shape


# In[3]:


df


# In[4]:


# calculating median
import math
median_test_score = math.floor(df['test_score(out of 10)'].median())
print(median_test_score)


# In[5]:


# Fill the Missing Value
df['test_score(out of 10)'] = df['test_score(out of 10)'].fillna(median_test_score)
df


# In[6]:


# Fill NaN values in the experience column with 'zero'
df['experience'] = df['experience'].fillna('zero')

# Display the updated dataframe
df


# In[7]:


# Next Step: Word to Number
get_ipython().system('pip install word2number')
from word2number import w2n
df['experience'] = df['experience'].apply(w2n.word_to_num)


# In[8]:


# Creating Regression Object and training it.
reg = linear_model.LinearRegression()
reg.fit(df[['experience','test_score(out of 10)','interview_score(out of 10)']],df[['salary($)']])


# In[9]:


# Predicting the First values 
reg.predict([[2,9,6]])


# In[10]:


# Predicting the second values 
reg.predict([[12,10,10]])


# In[ ]:




