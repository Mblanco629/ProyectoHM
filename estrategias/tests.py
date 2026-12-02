from django.test import SimpleTestCase
from django.urls import reverse


class EstrategiasTests(SimpleTestCase):
    def test_strategy_pages_render_with_project_stylesheet(self):
        for route_name in ("estrategia3", "estrategia_v1", "estrategia_v2"):
            with self.subTest(route_name=route_name):
                response = self.client.get(reverse(route_name))

                self.assertEqual(response.status_code, 200)
                self.assertContains(response, 'name="ticker"')
                self.assertContains(response, "/static/styles_ilai.")
                self.assertContains(response, "Estrategias")
                self.assertContains(response, "Estrategia V1")
                self.assertContains(response, "Estrategia V2")
                self.assertContains(response, "Estrategia V3")
