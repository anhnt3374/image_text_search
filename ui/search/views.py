from django.shortcuts import render

from django.http import JsonResponse

from .mock_data import (
    STORES,
    STORE_CATEGORIES,
    IMAGES,
)
# Create your views here.
def search(request):
    return render(request, 'search/index.html')

# FILTER API

def filter_api(request):

    return JsonResponse({
        "stores": STORES,
        "store_categories": STORE_CATEGORIES,
    })


# IMAGE API WITH PAGINATION

def image_api(request):

    page = int(request.GET.get("page", 1))

    stores = request.GET.getlist("stores[]")

    categories = request.GET.getlist("categories[]")

    page_size = 12

    filtered = IMAGES

    # FILTER STORE

    if stores:

        filtered = [
            x for x in filtered
            if x["store"] in stores
        ]

    # FILTER CATEGORY

    if categories:

        filtered = [
            x for x in filtered
            if x["category"] in categories
        ]

    total = len(filtered)

    start = (page - 1) * page_size
    end = start + page_size

    paginated = filtered[start:end]

    return JsonResponse({
        "items": paginated,
        "page": page,
        "total_pages": (total + page_size - 1) // page_size,
    })
