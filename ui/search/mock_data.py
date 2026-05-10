STORE_CATEGORIES = {
    "Amazon": [
        "Electronics",
        "Books",
        "Gaming",
    ],

    "Shopee": [
        "Clothes",
        "Beauty",
        "Accessories",
    ],

    "Lazada": [
        "Furniture",
        "Home Decor",
    ],

    "Tiki": [
        "Books",
        "Office",
    ],

    "Ebay": [
        "Vintage",
        "Collectibles",
    ],
}

STORES = list(STORE_CATEGORIES.keys())

IMAGES = []

id_counter = 1

for store, categories in STORE_CATEGORIES.items():

    for category in categories:

        for i in range(15):

            IMAGES.append({
                "id": id_counter,

                "title": f"{store} {category} {i}",

                "description": "Mock description",

                "image_url":
                    f"https://picsum.photos/seed/{store}-{category}-{i}/400/300",

                "store": store,

                "category": category,
            })

            id_counter += 1
