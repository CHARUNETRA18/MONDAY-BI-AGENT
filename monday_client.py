import os
import requests

MONDAY_API_URL = "https://api.monday.com/v2"

class MondayClient:
    def __init__(self):
        self.token = os.getenv("MONDAY_API_TOKEN")
        if not self.token:
            raise ValueError("MONDAY_API_TOKEN missing in .env")

    def _post(self, query: str, variables: dict):
        headers = {"Authorization": self.token, "Content-Type": "application/json"}
        r = requests.post(
            MONDAY_API_URL,
            json={"query": query, "variables": variables},
            headers=headers,
            timeout=30,
        )
        r.raise_for_status()
        data = r.json()
        if "errors" in data:
            raise RuntimeError(data["errors"])
        return data["data"]

    def fetch_board_items(self, board_id: int, limit: int = 50):
        # First page
        query_first = """
        query ($board_id: ID!, $limit: Int!) {
          boards(ids: [$board_id]) {
            items_page(limit: $limit) {
              cursor
              items {
                id
                name
                created_at
                updated_at
                group { title }
                column_values { id text type }
              }
            }
          }
        }
        """
        data = self._post(query_first, {"board_id": str(board_id), "limit": limit})
        page = data["boards"][0]["items_page"]
        items = page["items"]
        cursor = page.get("cursor")

        # Next pages (if any)
        query_next = """
        query ($cursor: String!, $limit: Int!) {
          next_items_page(cursor: $cursor, limit: $limit) {
            cursor
            items {
              id
              name
              created_at
              updated_at
              group { title }
              column_values { id text type }
            }
          }
        }
        """

        while cursor:
            data = self._post(query_next, {"cursor": cursor, "limit": limit})
            page = data["next_items_page"]
            items.extend(page["items"])
            cursor = page.get("cursor")

        return items