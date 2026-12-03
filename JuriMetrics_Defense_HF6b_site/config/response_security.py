"""Additional response headers on research/staff UI, not Django admin (uses inline JS)."""
class ResearchResponseSecurityMiddleware:
    def __init__(self,get_response):self.get_response=get_response
    def __call__(self,request):
        response=self.get_response(request)
        response.setdefault('Permissions-Policy','camera=(), microphone=(), geolocation=()')
        if request.path.startswith('/account/'):
            response['Cache-Control']='private, no-store, max-age=0'
        if request.path.startswith(('/legal-ai/','/control/','/desktop/')):
            response['Cache-Control']='private, no-store, max-age=0'
            response['Content-Security-Policy']=(
                "default-src 'self'; base-uri 'self'; object-src 'none'; frame-ancestors 'none'; "
                "script-src 'self'; style-src 'self'; img-src 'self' data:; font-src 'self'; "
                "connect-src 'self'; form-action 'self'")
        return response
