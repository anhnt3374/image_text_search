from django.urls import path

from .views import filter_api, search, search_api

urlpatterns = [
    path("", search, name="search"),
    path("api/filters/", filter_api, name="filter_api"),
    path("api/search/", search_api, name="search_api"),
]
