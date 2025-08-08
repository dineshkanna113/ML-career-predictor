# AI Career Predictor - Production Deployment Guide

This guide provides comprehensive instructions for deploying the AI Career Predictor application in a production environment.

## 🚀 Quick Start

### Prerequisites

- Docker and Docker Compose installed
- At least 4GB RAM and 2 CPU cores
- SSL certificates (for HTTPS)
- Domain name (optional but recommended)

### 1. Environment Setup

Create a `.env` file in the project root:

```bash
# Application Settings
FLASK_ENV=production
SECRET_KEY=your-super-secret-key-here-change-this
PORT=5000

# Database (optional for future use)
DATABASE_URL=postgresql://user:password@localhost/dbname

# Redis (for caching and rate limiting)
REDIS_URL=redis://redis:6379

# Monitoring
PROMETHEUS_ENABLED=true
GRAFANA_ENABLED=true

# Logging
LOG_LEVEL=INFO
LOG_FILE=logs/app.log
```

### 2. SSL Certificates

For production, you need SSL certificates. Create the SSL directory:

```bash
mkdir ssl
```

#### Option A: Let's Encrypt (Recommended)
```bash
# Install certbot
sudo apt-get install certbot

# Generate certificates
sudo certbot certonly --standalone -d yourdomain.com

# Copy certificates to ssl directory
sudo cp /etc/letsencrypt/live/yourdomain.com/fullchain.pem ssl/cert.pem
sudo cp /etc/letsencrypt/live/yourdomain.com/privkey.pem ssl/key.pem
```

#### Option B: Self-signed (Development)
```bash
# Generate self-signed certificates
openssl req -x509 -nodes -days 365 -newkey rsa:2048 \
    -keyout ssl/key.pem -out ssl/cert.pem \
    -subj "/C=US/ST=State/L=City/O=Organization/CN=localhost"
```

### 3. Build and Deploy

```bash
# Build the application
docker-compose build

# Start all services
docker-compose up -d

# Check service status
docker-compose ps

# View logs
docker-compose logs -f app
```

### 4. Verify Deployment

```bash
# Health check
curl https://yourdomain.com/api/health

# Test prediction endpoint
curl -X POST https://yourdomain.com/predict \
  -H "Content-Type: application/json" \
  -d '{"job_title":"Software Engineer","skills":["python","react"],"experience_level":"mid"}'
```

## 📊 Monitoring Setup

### Prometheus Configuration

Create `prometheus.yml`:

```yaml
global:
  scrape_interval: 15s

scrape_configs:
  - job_name: 'ai-career-predictor'
    static_configs:
      - targets: ['app:5000']
    metrics_path: '/metrics'
    scrape_interval: 5s

  - job_name: 'redis'
    static_configs:
      - targets: ['redis:6379']

  - job_name: 'nginx'
    static_configs:
      - targets: ['nginx:80']
```

### Grafana Dashboards

1. Access Grafana at `http://yourdomain.com:3000`
2. Login with `admin/admin`
3. Add Prometheus as a data source
4. Import the provided dashboard JSON

## 🔧 Configuration Options

### Application Configuration

The application uses environment-based configuration:

- **Development**: `FLASK_ENV=development`
- **Production**: `FLASK_ENV=production`
- **Testing**: `FLASK_ENV=testing`

### Rate Limiting

Configure rate limits in `nginx.conf`:

```nginx
# API endpoints: 10 requests per second
limit_req_zone $binary_remote_addr zone=api:10m rate=10r/s;

# Prediction endpoint: 5 requests per second
limit_req zone=api burst=5 nodelay;
```

### Caching

Redis is used for caching predictions and skills:

- Prediction cache TTL: 600 seconds (10 minutes)
- Skills cache TTL: 3600 seconds (1 hour)
- Model metadata cache TTL: 86400 seconds (24 hours)

## 🔒 Security Considerations

### 1. Environment Variables

Never commit sensitive data to version control:

```bash
# Generate a secure secret key
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

### 2. Firewall Configuration

```bash
# Allow only necessary ports
sudo ufw allow 80/tcp
sudo ufw allow 443/tcp
sudo ufw allow 22/tcp
sudo ufw enable
```

### 3. SSL/TLS Configuration

The nginx configuration includes:

- TLS 1.2 and 1.3 only
- Strong cipher suites
- HSTS headers
- Security headers

### 4. API Security

- Rate limiting on all endpoints
- Input validation and sanitization
- CORS configuration
- Request size limits

## 📈 Performance Optimization

### 1. Gunicorn Configuration

The application uses Gunicorn with:

- 4 worker processes
- 120-second timeout
- Access and error logging

### 2. Nginx Optimization

- Gzip compression enabled
- Static file caching
- Connection pooling
- Load balancing ready

### 3. Caching Strategy

- Redis for session storage
- Prediction result caching
- Skills list caching
- Model metadata caching

## 🔍 Monitoring and Logging

### 1. Application Logs

Logs are stored in `logs/` directory:

- `app.log`: Application logs
- `error.log`: Error logs only
- `access.log`: HTTP access logs

### 2. Health Checks

The application provides health check endpoints:

- `/api/health`: Basic health status
- `/api/stats`: Detailed statistics (requires API key)

### 3. Metrics

Prometheus metrics available at `/metrics`:

- Request counts and durations
- Error rates
- Cache hit rates
- Model prediction times

## 🚨 Troubleshooting

### Common Issues

#### 1. Application Won't Start

```bash
# Check logs
docker-compose logs app

# Verify environment variables
docker-compose exec app env | grep FLASK

# Check port availability
netstat -tulpn | grep 5000
```

#### 2. SSL Certificate Issues

```bash
# Test SSL configuration
openssl s_client -connect yourdomain.com:443 -servername yourdomain.com

# Check certificate expiration
openssl x509 -in ssl/cert.pem -text -noout | grep "Not After"
```

#### 3. Performance Issues

```bash
# Check resource usage
docker stats

# Monitor logs for slow queries
docker-compose logs app | grep "slow"

# Check Redis memory usage
docker-compose exec redis redis-cli info memory
```

### Debug Mode

For debugging, run in development mode:

```bash
# Override environment
FLASK_ENV=development docker-compose up

# Or run directly
python app.py
```

## 🔄 Updates and Maintenance

### 1. Application Updates

```bash
# Pull latest changes
git pull origin main

# Rebuild and restart
docker-compose down
docker-compose build --no-cache
docker-compose up -d
```

### 2. Database Migrations

When adding database support:

```bash
# Run migrations
docker-compose exec app flask db upgrade

# Create migration
docker-compose exec app flask db migrate -m "Description"
```

### 3. SSL Certificate Renewal

For Let's Encrypt certificates:

```bash
# Renew certificates
sudo certbot renew

# Copy new certificates
sudo cp /etc/letsencrypt/live/yourdomain.com/fullchain.pem ssl/cert.pem
sudo cp /etc/letsencrypt/live/yourdomain.com/privkey.pem ssl/key.pem

# Reload nginx
docker-compose restart nginx
```

## 📋 Maintenance Checklist

### Daily
- [ ] Check application logs for errors
- [ ] Monitor system resources
- [ ] Verify health check endpoints

### Weekly
- [ ] Review performance metrics
- [ ] Check SSL certificate expiration
- [ ] Update dependencies if needed
- [ ] Backup data and configurations

### Monthly
- [ ] Security updates
- [ ] Performance optimization review
- [ ] Capacity planning
- [ ] Disaster recovery testing

## 🆘 Support

For issues and support:

1. Check the logs: `docker-compose logs -f`
2. Review this deployment guide
3. Check the main README.md for application details
4. Open an issue on the project repository

## 📚 Additional Resources

- [Flask Production Deployment](https://flask.palletsprojects.com/en/2.3.x/deploying/)
- [Docker Best Practices](https://docs.docker.com/develop/dev-best-practices/)
- [Nginx Configuration](https://nginx.org/en/docs/)
- [SSL/TLS Security](https://ssl-config.mozilla.org/)
