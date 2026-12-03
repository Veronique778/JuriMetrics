from django.contrib import admin
from .models import LegalRecord, LegalPair, PairVote

@admin.register(LegalRecord)
class LegalRecordAdmin(admin.ModelAdmin):
    list_display=('case_id','article','part','court','source_verified','full_text_verified','facts_verified')
    search_fields=('case_id','case_number','court')
    list_filter=('source_verified','full_text_verified','facts_verified')
    readonly_fields=tuple(field.name for field in LegalRecord._meta.fields)
    def has_add_permission(self,request):return False
    def has_change_permission(self,request,obj=None):return False
    def has_delete_permission(self,request,obj=None):return False

@admin.register(LegalPair)
class LegalPairAdmin(admin.ModelAdmin):
    list_display=('left','right','status','priority','reviewer','reviewed_at')
    search_fields=('left__case_id','right__case_id')
    list_filter=('status','priority')
    def has_module_permission(self, request): return bool(request.user.is_superuser)
    def has_view_permission(self, request, obj=None): return bool(request.user.is_superuser)
    readonly_fields=('left','right','status','rationale','reviewer','reviewed_at','left_digest','right_digest',
                     'similarity_hint','priority','assistant_reason')
    def has_add_permission(self,request):return False
    def has_change_permission(self,request,obj=None):return False
    def has_delete_permission(self,request,obj=None):return False


@admin.register(PairVote)
class PairVoteAdmin(admin.ModelAdmin):
    def has_module_permission(self, request): return bool(request.user.is_superuser)
    def has_view_permission(self, request, obj=None): return bool(request.user.is_superuser)
    list_display=('pair','reviewer','status','updated_at')
    search_fields=('pair__left__case_id','pair__right__case_id','reviewer__username')
    list_filter=('status','updated_at')
    readonly_fields=tuple(field.name for field in PairVote._meta.fields)
    def has_add_permission(self, request): return False
    def has_change_permission(self, request, obj=None): return False
    def has_delete_permission(self, request, obj=None): return False
