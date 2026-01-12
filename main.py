import nltk 
import re 
import string
# Download required NLTK resources (run once)
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer

#Input text
text = ("My name is Vo Ho Vinh Hung, born in 04/10/2004. Currently, Im a third-year student in majoring English for Logistics. Im come from Cu Chi district, Ho Chi Minh city." 
"In my free time, I enjoy watching movies and listening to musics. When I want to relax or improve my-self, I usually go jogging or study on my own." 
)
print("ORIGINAL TEXT:\n", text)
print("-" * 60)

#Tokenization
tokens = word_tokenize(text)
print("TOKEN:\n", tokens)
print("-" * 60)

#Lowercasing
lower_tokens = [token.lower() for token in tokens]
print("LOWERCASED TOKENS:\n", lower_tokens)
print("-" * 60)

#Stopword Removal
stop_words = set(stopwords.words('english'))
filtered_tokens = [token for token in lower_tokens if token not in stop_words]
print("FILTERED TOKENS (STOPWORDS REMOVED):\n", filtered_tokens)
print("-" * 60)

#Punctuation Removal
punctuaion_table = str.maketrans('', '', string.punctuation)
punctuation_free_tokens = [token.translate(punctuaion_table) for token in filtered_tokens if token.translate(punctuaion_table)]
print("PUNCTUATION FREE TOKENS:\n", punctuation_free_tokens)
print("-" * 60)

#Stemming
stemmer = PorterStemmer()
stemmed_tokens = [stemmer.stem(token) for token in punctuation_free_tokens]
print("STEMMED TOKENS:\n", stemmed_tokens)
print("-" * 60)

#Lemmatization
lemmatizer = WordNetLemmatizer()
lemmatized_tokens = [lemmatizer.lemmatize(token) for token in punctuation_free_tokens]
print("LEMMATIZED TOKENS:\n", lemmatized_tokens)
print("-" * 60)

#Text Normalization Function
def normalize_text(input_text):
    # Tokenization
    tokens = word_tokenize(input_text)
    # Lowercasing
    lower_tokens = [token.lower() for token in tokens]
    # Stopword Removal
    stop_words = set(stopwords.words('english'))
    filtered_tokens = [token for token in lower_tokens if token not in stop_words]
    # Punctuation Removal
    punctuaion_table = str.maketrans('', '', string.punctuation)
    punctuation_free_tokens = [token.translate(punctuaion_table) for token in filtered_tokens if token.translate(punctuaion_table)]
    # Lemmatization
    lemmatizer = WordNetLemmatizer()
    lemmatized_tokens = [lemmatizer.lemmatize(token) for token in punctuation_free_tokens]
    
    return lemmatized_tokens    
