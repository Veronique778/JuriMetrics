from django.contrib import admin
from .models import AuditEvent

@admin.register(AuditEvent)
class AuditEventAdmin(admin.ModelAdmin):
    list_display=('created_at','actor','action','target_type','target_id')
    list_filter=('action','target_type','created_at')
    search_fields=('actor__username','target_id')
    ordering=('-created_at',)
    readonly_fields=('created_at','actor','action','target_type','target_id','summary')
    list_per_page=35
    def has_add_permission(self,request):return False
    def has_change_permission(self,request,obj=None):return False
    def has_delete_permission(self,request,obj=None):return False
