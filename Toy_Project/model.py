import pickle

with open('Toy_Project/web.pkl', 'rb') as file:
    loaded_object = pickle.load(file)

print(loaded_object)
