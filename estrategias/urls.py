from django.urls import path

from . import views


urlpatterns = [
    path("estrategia3/", views.estrategia3, name="estrategia3"),
    path("estrategiav1/", views.estrategia_v1, name="estrategia_v1"),
    path("estrategiav2/", views.estrategia_v2, name="estrategia_v2"),
]
