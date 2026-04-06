
import unittest
from unittest.mock import MagicMock, patch
import sys
import os

# Add parent directory to path to import modules
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from tool_discovery_selection_demo import Tool, VectorBasedToolDiscovery, ContextAwareToolSelector

class TestRealDiscovery(unittest.TestCase):
    def setUp(self):
        self.mock_client = MagicMock()
        # Mock embeddings: return a simple vector based on length of text or fixed
        self.mock_client.get_embeddings.side_effect = lambda text: [0.1] * 5 if "weather" in text else [0.9] * 5
        
        self.tool1 = Tool(name="get_weather", description="Check weather", category="info", tags=["weather"])
        self.tool2 = Tool(name="send_email", description="Send email", category="comm", tags=["email"])
        
    def test_vector_discovery(self):
        discovery = VectorBasedToolDiscovery(self.mock_client)
        
        # Test 1: Register tool triggers embedding calculation
        discovery.register_tool(self.tool1)
        self.mock_client.get_embeddings.assert_called_once()
        self.assertIsNotNone(self.tool1.embedding)
        
        # Register second tool
        discovery.register_tool(self.tool2)
        
        # Test 2: Discovery
        # Query matching tool1
        results = discovery.discover_by_semantics("check weather")
        self.assertEqual(results[0][0].name, "get_weather")
        
    def test_intent_analysis_call(self):
        selector = ContextAwareToolSelector(client=self.mock_client)
        
        # Mock 大模型 response
        mock_response = """
        {
            "intent": "query",
            "keywords": ["weather", "shanghai"],
            "entities": ["Shanghai"],
            "confidence": 0.95
        }
        """
        self.mock_client.call_model.return_value = mock_response
        
        result = selector.analyze_context("Check weather in Shanghai")
        
        self.assertEqual(result["intent"], "query")
        self.assertEqual(result["keywords"], ["weather", "shanghai"])
        self.mock_client.call_model.assert_called_once()

if __name__ == '__main__':
    unittest.main()
