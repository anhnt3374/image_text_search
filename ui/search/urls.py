from django.urls import path

from .views import (
    search,
    filter_api,
    image_api,
)

urlpatterns = [
    path('', search, name='search'),

    path('api/filters/', filter_api),
    path('api/images/', image_api),
]
