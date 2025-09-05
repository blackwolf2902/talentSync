from django.db import models

# Create your models here.
class Upload(models.Model):
    resume = models.FileField(upload_to='resumes/')
    job_description = models.TextField()
    created_at = models.DateTimeField(auto_now_add=True)