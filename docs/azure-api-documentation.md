# Azure API Management - Comprehensive Documentation

This guide provides comprehensive documentation for Azure API Management (APIM), covering API complexity levels, implementation patterns, testing strategies, and enterprise integration scenarios.

## Table of Contents

1. [Overview](#overview)
2. [API Complexity Levels](#api-complexity-levels)
   - [Low Complexity APIs](#low-complexity-apis)
   - [Medium Complexity APIs](#medium-complexity-apis)
   - [High Complexity APIs](#high-complexity-apis)
3. [API Creation and Implementation](#api-creation-and-implementation)
4. [Testing Strategies](#testing-strategies)
5. [API Policies](#api-policies)
6. [Vendor Access Configuration](#vendor-access-configuration)
7. [Data Lake Integration](#data-lake-integration)

---

## Overview

Azure API Management (APIM) is a hybrid, multi-cloud management platform for APIs across all environments. It provides a unified way to manage, secure, and analyze APIs.

### Key Components

- **API Gateway**: Entry point for all API calls, enforces policies, and routes requests
- **Developer Portal**: Auto-generated website for API documentation
- **Azure Portal**: Administrative interface for API configuration
- **Management Plane**: REST API for programmatic management

### Architecture Patterns

```
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│   Consumers     │────▶│   API Gateway   │────▶│  Backend APIs   │
│  (Apps/Users)   │     │    (APIM)       │     │   (Services)    │
└─────────────────┘     └─────────────────┘     └─────────────────┘
                              │
                        ┌─────┴─────┐
                        │  Policies  │
                        │  Security  │
                        │  Analytics │
                        └───────────┘
```

---

## API Complexity Levels

### Low Complexity APIs

Low complexity APIs are simple, single-endpoint services with minimal transformation logic.

#### Characteristics
- Direct passthrough to backend
- Simple authentication (API key or basic auth)
- Minimal or no data transformation
- Basic caching strategies
- Single data source

#### Example 1: Health Check API

**OpenAPI Specification:**

```yaml
openapi: 3.0.1
info:
  title: Health Check API
  description: Simple health monitoring endpoint
  version: '1.0'
paths:
  /health:
    get:
      summary: Get service health status
      operationId: getHealth
      responses:
        '200':
          description: Service is healthy
          content:
            application/json:
              schema:
                type: object
                properties:
                  status:
                    type: string
                    example: 'healthy'
                  timestamp:
                    type: string
                    format: date-time
                  version:
                    type: string
```

**APIM Policy:**

```xml
<policies>
    <inbound>
        <base />
        <cache-lookup vary-by-developer="false"
                      vary-by-developer-groups="false"
                      downstream-caching-type="none">
            <vary-by-header>Accept</vary-by-header>
        </cache-lookup>
    </inbound>
    <backend>
        <base />
    </backend>
    <outbound>
        <base />
        <cache-store duration="60" />
        <set-header name="X-Cache-Status" exists-action="override">
            <value>@(context.Response.Headers.ContainsKey("X-Cache") ? "HIT" : "MISS")</value>
        </set-header>
    </outbound>
    <on-error>
        <base />
    </on-error>
</policies>
```

#### Example 2: Configuration API

**Use Case:** Retrieve application configuration settings

```yaml
openapi: 3.0.1
info:
  title: Configuration API
  version: '1.0'
paths:
  /config/{appName}:
    get:
      summary: Get application configuration
      parameters:
        - name: appName
          in: path
          required: true
          schema:
            type: string
      responses:
        '200':
          description: Configuration retrieved successfully
          content:
            application/json:
              schema:
                $ref: '#/components/schemas/AppConfig'
components:
  schemas:
    AppConfig:
      type: object
      properties:
        appName:
          type: string
        environment:
          type: string
        settings:
          type: object
          additionalProperties: true
```

**APIM Policy with Named Values:**

```xml
<policies>
    <inbound>
        <base />
        <set-backend-service base-url="{{config-backend-url}}" />
        <set-header name="Ocp-Apim-Subscription-Key" exists-action="delete" />
        <set-header name="X-Request-ID" exists-action="override">
            <value>@(context.RequestId.ToString())</value>
        </set-header>
    </inbound>
    <backend>
        <base />
    </backend>
    <outbound>
        <base />
        <set-header name="X-Content-Type-Options" exists-action="override">
            <value>nosniff</value>
        </set-header>
    </outbound>
    <on-error>
        <base />
        <return-response>
            <set-status code="500" reason="Internal Server Error" />
            <set-body>@{
                return new JObject(
                    new JProperty("error", "Configuration service unavailable"),
                    new JProperty("requestId", context.RequestId)
                ).ToString();
            }</set-body>
        </return-response>
    </on-error>
</policies>
```

#### Example 3: Static Data Lookup API

**Use Case:** Country/region code lookup

```xml
<policies>
    <inbound>
        <base />
        <cache-lookup vary-by-developer="false"
                      vary-by-developer-groups="false">
            <vary-by-query-parameter>code</vary-by-query-parameter>
        </cache-lookup>
    </inbound>
    <backend>
        <base />
    </backend>
    <outbound>
        <base />
        <cache-store duration="3600" />
    </outbound>
    <on-error>
        <base />
    </on-error>
</policies>
```

---

### Medium Complexity APIs

Medium complexity APIs involve multiple operations, data transformation, or conditional logic.

#### Characteristics
- Multiple endpoints/operations
- Request/response transformation
- Conditional routing based on headers or content
- Integration with multiple backend services
- Moderate caching strategies
- Error handling and retry logic

#### Example 1: Data Aggregation API

**Use Case:** Aggregate data from multiple backend services

**OpenAPI Specification:**

```yaml
openapi: 3.0.1
info:
  title: Customer 360 API
  description: Aggregated customer information from multiple sources
  version: '1.0'
paths:
  /customers/{customerId}/profile:
    get:
      summary: Get complete customer profile
      parameters:
        - name: customerId
          in: path
          required: true
          schema:
            type: string
      responses:
        '200':
          description: Customer profile retrieved
          content:
            application/json:
              schema:
                $ref: '#/components/schemas/CustomerProfile'
components:
  schemas:
    CustomerProfile:
      type: object
      properties:
        personalInfo:
          type: object
        accountInfo:
          type: object
        preferences:
          type: object
        recentActivity:
          type: array
          items:
            type: object
```

**APIM Policy with Parallel Calls:**

```xml
<policies>
    <inbound>
        <base />
        <set-variable name="customerId" value="@(context.Request.MatchedParameters["customerId"])" />
    </inbound>
    <backend>
        <base />
    </backend>
    <outbound>
        <base />
        <!-- Make parallel calls to multiple backends -->
        <send-request mode="new" response-variable-name="personalInfo" timeout="20" ignore-error="true">
            <set-url>@($"https://personal-api.backend.com/customers/{context.Variables["customerId"]}")</set-url>
            <set-method>GET</set-method>
            <set-header name="Authorization" exists-action="override">
                <value>@("Bearer " + context.Variables["backendToken"])</value>
            </set-header>
        </send-request>

        <send-request mode="new" response-variable-name="accountInfo" timeout="20" ignore-error="true">
            <set-url>@($"https://account-api.backend.com/customers/{context.Variables["customerId"]}/account")</set-url>
            <set-method>GET</set-method>
            <set-header name="Authorization" exists-action="override">
                <value>@("Bearer " + context.Variables["backendToken"])</value>
            </set-header>
        </send-request>

        <send-request mode="new" response-variable-name="preferences" timeout="20" ignore-error="true">
            <set-url>@($"https://preferences-api.backend.com/customers/{context.Variables["customerId"]}/preferences")</set-url>
            <set-method>GET</set-method>
            <set-header name="Authorization" exists-action="override">
                <value>@("Bearer " + context.Variables["backendToken"])</value>
            </set-header>
        </send-request>

        <!-- Aggregate responses -->
        <return-response>
            <set-status code="200" reason="OK" />
            <set-header name="Content-Type" exists-action="override">
                <value>application/json</value>
            </set-header>
            <set-body>@{
                var personalInfo = ((IResponse)context.Variables["personalInfo"]).Body.As<JObject>();
                var accountInfo = ((IResponse)context.Variables["accountInfo"]).Body.As<JObject>();
                var preferences = ((IResponse)context.Variables["preferences"]).Body.As<JObject>();

                return new JObject(
                    new JProperty("customerId", context.Variables["customerId"]),
                    new JProperty("personalInfo", personalInfo),
                    new JProperty("accountInfo", accountInfo),
                    new JProperty("preferences", preferences),
                    new JProperty("aggregatedAt", DateTime.UtcNow.ToString("o"))
                ).ToString();
            }</set-body>
        </return-response>
    </outbound>
    <on-error>
        <base />
    </on-error>
</policies>
```

#### Example 2: Conditional Routing API

**Use Case:** Route requests based on customer tier or region

```xml
<policies>
    <inbound>
        <base />
        <!-- Extract routing information -->
        <set-variable name="customerTier" value="@(context.Request.Headers.GetValueOrDefault("X-Customer-Tier", "standard"))" />
        <set-variable name="region" value="@(context.Request.Headers.GetValueOrDefault("X-Region", "us-east"))" />

        <!-- Route based on customer tier -->
        <choose>
            <when condition="@(context.Variables.GetValueOrDefault<string>("customerTier") == "premium")">
                <set-backend-service base-url="https://premium-backend.contoso.com" />
                <set-header name="X-Priority" exists-action="override">
                    <value>high</value>
                </set-header>
            </when>
            <when condition="@(context.Variables.GetValueOrDefault<string>("customerTier") == "enterprise")">
                <set-backend-service base-url="https://enterprise-backend.contoso.com" />
                <set-header name="X-Priority" exists-action="override">
                    <value>critical</value>
                </set-header>
                <set-query-parameter name="dedicatedPool" exists-action="override">
                    <value>true</value>
                </set-query-parameter>
            </when>
            <otherwise>
                <set-backend-service base-url="https://standard-backend.contoso.com" />
            </otherwise>
        </choose>

        <!-- Regional routing -->
        <choose>
            <when condition="@(context.Variables.GetValueOrDefault<string>("region").StartsWith("eu"))">
                <set-header name="X-Data-Residency" exists-action="override">
                    <value>EU</value>
                </set-header>
            </when>
            <when condition="@(context.Variables.GetValueOrDefault<string>("region").StartsWith("ap"))">
                <set-header name="X-Data-Residency" exists-action="override">
                    <value>APAC</value>
                </set-header>
            </when>
        </choose>
    </inbound>
    <backend>
        <base />
    </backend>
    <outbound>
        <base />
    </outbound>
    <on-error>
        <base />
    </on-error>
</policies>
```

#### Example 3: SOAP to REST Transformation

**Use Case:** Expose legacy SOAP service as REST API

```xml
<policies>
    <inbound>
        <base />
        <!-- Transform REST request to SOAP -->
        <set-variable name="requestBody" value="@(context.Request.Body.As<JObject>())" />
        <set-header name="Content-Type" exists-action="override">
            <value>text/xml; charset=utf-8</value>
        </set-header>
        <set-header name="SOAPAction" exists-action="override">
            <value>http://tempuri.org/GetCustomer</value>
        </set-header>
        <set-body>@{
            var request = (JObject)context.Variables["requestBody"];
            return $@"<?xml version=""1.0"" encoding=""utf-8""?>
            <soap:Envelope xmlns:soap=""http://schemas.xmlsoap.org/soap/envelope/"">
                <soap:Body>
                    <GetCustomer xmlns=""http://tempuri.org/"">
                        <customerId>{request["customerId"]}</customerId>
                    </GetCustomer>
                </soap:Body>
            </soap:Envelope>";
        }</set-body>
    </inbound>
    <backend>
        <base />
    </backend>
    <outbound>
        <base />
        <!-- Transform SOAP response to REST -->
        <set-header name="Content-Type" exists-action="override">
            <value>application/json</value>
        </set-header>
        <set-body>@{
            var soapResponse = context.Response.Body.As<XElement>();
            XNamespace ns = "http://tempuri.org/";

            var customer = soapResponse.Descendants(ns + "GetCustomerResult").FirstOrDefault();

            if (customer != null)
            {
                return new JObject(
                    new JProperty("customerId", customer.Element(ns + "CustomerId")?.Value),
                    new JProperty("name", customer.Element(ns + "Name")?.Value),
                    new JProperty("email", customer.Element(ns + "Email")?.Value),
                    new JProperty("phone", customer.Element(ns + "Phone")?.Value)
                ).ToString();
            }

            return new JObject(
                new JProperty("error", "Customer not found")
            ).ToString();
        }</set-body>
    </outbound>
    <on-error>
        <base />
        <return-response>
            <set-status code="500" reason="Internal Server Error" />
            <set-header name="Content-Type" exists-action="override">
                <value>application/json</value>
            </set-header>
            <set-body>@{
                return new JObject(
                    new JProperty("error", "Failed to process SOAP request"),
                    new JProperty("details", context.LastError.Message)
                ).ToString();
            }</set-body>
        </return-response>
    </on-error>
</policies>
```

---

### High Complexity APIs

High complexity APIs involve sophisticated orchestration, state management, and enterprise patterns.

#### Characteristics
- Complex business logic orchestration
- State management across multiple calls
- Saga/transaction patterns
- Event-driven architectures
- Real-time processing
- Advanced security requirements
- Circuit breaker and resilience patterns

#### Example 1: Order Processing API with Saga Pattern

**Use Case:** Multi-step order processing with compensation

**OpenAPI Specification:**

```yaml
openapi: 3.0.1
info:
  title: Order Processing API
  description: Complex order processing with saga pattern
  version: '1.0'
paths:
  /orders:
    post:
      summary: Create and process a new order
      requestBody:
        required: true
        content:
          application/json:
            schema:
              $ref: '#/components/schemas/OrderRequest'
      responses:
        '201':
          description: Order created and processed
          content:
            application/json:
              schema:
                $ref: '#/components/schemas/OrderResponse'
        '409':
          description: Order processing conflict
        '500':
          description: Order processing failed
components:
  schemas:
    OrderRequest:
      type: object
      required:
        - customerId
        - items
        - paymentMethod
      properties:
        customerId:
          type: string
        items:
          type: array
          items:
            $ref: '#/components/schemas/OrderItem'
        paymentMethod:
          $ref: '#/components/schemas/PaymentMethod'
        shippingAddress:
          $ref: '#/components/schemas/Address'
    OrderItem:
      type: object
      properties:
        productId:
          type: string
        quantity:
          type: integer
        price:
          type: number
    PaymentMethod:
      type: object
      properties:
        type:
          type: string
          enum: [credit_card, bank_transfer, digital_wallet]
        token:
          type: string
    Address:
      type: object
      properties:
        street:
          type: string
        city:
          type: string
        country:
          type: string
        postalCode:
          type: string
    OrderResponse:
      type: object
      properties:
        orderId:
          type: string
        status:
          type: string
        totalAmount:
          type: number
        estimatedDelivery:
          type: string
          format: date
```

**APIM Policy with Saga Pattern:**

```xml
<policies>
    <inbound>
        <base />
        <set-variable name="orderId" value="@(Guid.NewGuid().ToString())" />
        <set-variable name="orderRequest" value="@(context.Request.Body.As<JObject>(preserveContent: true))" />
        <set-variable name="sagaState" value="@(new JObject(
            new JProperty("orderId", context.Variables["orderId"]),
            new JProperty("steps", new JArray()),
            new JProperty("status", "initiated")
        ))" />
    </inbound>
    <backend>
        <base />
    </backend>
    <outbound>
        <base />

        <!-- Step 1: Validate Inventory -->
        <send-request mode="new" response-variable-name="inventoryResponse" timeout="30" ignore-error="false">
            <set-url>https://inventory-api.backend.com/reserve</set-url>
            <set-method>POST</set-method>
            <set-header name="Content-Type" exists-action="override">
                <value>application/json</value>
            </set-header>
            <set-body>@{
                var order = (JObject)context.Variables["orderRequest"];
                return new JObject(
                    new JProperty("orderId", context.Variables["orderId"]),
                    new JProperty("items", order["items"])
                ).ToString();
            }</set-body>
        </send-request>

        <!-- Check inventory response -->
        <choose>
            <when condition="@(((IResponse)context.Variables["inventoryResponse"]).StatusCode != 200)">
                <return-response>
                    <set-status code="409" reason="Inventory Unavailable" />
                    <set-body>@{
                        return new JObject(
                            new JProperty("orderId", context.Variables["orderId"]),
                            new JProperty("error", "Insufficient inventory"),
                            new JProperty("step", "inventory_reservation")
                        ).ToString();
                    }</set-body>
                </return-response>
            </when>
        </choose>

        <!-- Step 2: Process Payment -->
        <send-request mode="new" response-variable-name="paymentResponse" timeout="30" ignore-error="false">
            <set-url>https://payment-api.backend.com/process</set-url>
            <set-method>POST</set-method>
            <set-header name="Content-Type" exists-action="override">
                <value>application/json</value>
            </set-header>
            <set-body>@{
                var order = (JObject)context.Variables["orderRequest"];
                var inventory = ((IResponse)context.Variables["inventoryResponse"]).Body.As<JObject>();
                return new JObject(
                    new JProperty("orderId", context.Variables["orderId"]),
                    new JProperty("customerId", order["customerId"]),
                    new JProperty("amount", inventory["totalAmount"]),
                    new JProperty("paymentMethod", order["paymentMethod"])
                ).ToString();
            }</set-body>
        </send-request>

        <!-- Check payment response - compensate if failed -->
        <choose>
            <when condition="@(((IResponse)context.Variables["paymentResponse"]).StatusCode != 200)">
                <!-- Compensate: Release inventory -->
                <send-request mode="new" response-variable-name="compensateInventory" timeout="30" ignore-error="true">
                    <set-url>@($"https://inventory-api.backend.com/release/{context.Variables["orderId"]}")</set-url>
                    <set-method>DELETE</set-method>
                </send-request>
                <return-response>
                    <set-status code="402" reason="Payment Failed" />
                    <set-body>@{
                        return new JObject(
                            new JProperty("orderId", context.Variables["orderId"]),
                            new JProperty("error", "Payment processing failed"),
                            new JProperty("step", "payment_processing"),
                            new JProperty("compensated", new JArray("inventory_reservation"))
                        ).ToString();
                    }</set-body>
                </return-response>
            </when>
        </choose>

        <!-- Step 3: Create Shipment -->
        <send-request mode="new" response-variable-name="shipmentResponse" timeout="30" ignore-error="false">
            <set-url>https://shipping-api.backend.com/shipments</set-url>
            <set-method>POST</set-method>
            <set-header name="Content-Type" exists-action="override">
                <value>application/json</value>
            </set-header>
            <set-body>@{
                var order = (JObject)context.Variables["orderRequest"];
                return new JObject(
                    new JProperty("orderId", context.Variables["orderId"]),
                    new JProperty("address", order["shippingAddress"]),
                    new JProperty("items", order["items"])
                ).ToString();
            }</set-body>
        </send-request>

        <!-- Check shipment response - compensate if failed -->
        <choose>
            <when condition="@(((IResponse)context.Variables["shipmentResponse"]).StatusCode != 200)">
                <!-- Compensate: Refund payment -->
                <send-request mode="new" response-variable-name="compensatePayment" timeout="30" ignore-error="true">
                    <set-url>@($"https://payment-api.backend.com/refund/{context.Variables["orderId"]}")</set-url>
                    <set-method>POST</set-method>
                </send-request>
                <!-- Compensate: Release inventory -->
                <send-request mode="new" response-variable-name="compensateInventory" timeout="30" ignore-error="true">
                    <set-url>@($"https://inventory-api.backend.com/release/{context.Variables["orderId"]}")</set-url>
                    <set-method>DELETE</set-method>
                </send-request>
                <return-response>
                    <set-status code="500" reason="Shipment Creation Failed" />
                    <set-body>@{
                        return new JObject(
                            new JProperty("orderId", context.Variables["orderId"]),
                            new JProperty("error", "Shipment creation failed"),
                            new JProperty("step", "shipment_creation"),
                            new JProperty("compensated", new JArray("payment_processing", "inventory_reservation"))
                        ).ToString();
                    }</set-body>
                </return-response>
            </when>
        </choose>

        <!-- Step 4: Send Confirmation -->
        <send-request mode="new" response-variable-name="notificationResponse" timeout="10" ignore-error="true">
            <set-url>https://notification-api.backend.com/send</set-url>
            <set-method>POST</set-method>
            <set-header name="Content-Type" exists-action="override">
                <value>application/json</value>
            </set-header>
            <set-body>@{
                var order = (JObject)context.Variables["orderRequest"];
                return new JObject(
                    new JProperty("type", "order_confirmation"),
                    new JProperty("orderId", context.Variables["orderId"]),
                    new JProperty("customerId", order["customerId"])
                ).ToString();
            }</set-body>
        </send-request>

        <!-- Return success response -->
        <return-response>
            <set-status code="201" reason="Order Created" />
            <set-header name="Content-Type" exists-action="override">
                <value>application/json</value>
            </set-header>
            <set-body>@{
                var payment = ((IResponse)context.Variables["paymentResponse"]).Body.As<JObject>();
                var shipment = ((IResponse)context.Variables["shipmentResponse"]).Body.As<JObject>();

                return new JObject(
                    new JProperty("orderId", context.Variables["orderId"]),
                    new JProperty("status", "confirmed"),
                    new JProperty("totalAmount", payment["amount"]),
                    new JProperty("paymentTransactionId", payment["transactionId"]),
                    new JProperty("trackingNumber", shipment["trackingNumber"]),
                    new JProperty("estimatedDelivery", shipment["estimatedDelivery"]),
                    new JProperty("createdAt", DateTime.UtcNow.ToString("o"))
                ).ToString();
            }</set-body>
        </return-response>
    </outbound>
    <on-error>
        <base />
        <!-- Global error handler with compensation -->
        <return-response>
            <set-status code="500" reason="Order Processing Failed" />
            <set-header name="Content-Type" exists-action="override">
                <value>application/json</value>
            </set-header>
            <set-body>@{
                return new JObject(
                    new JProperty("orderId", context.Variables.ContainsKey("orderId") ? context.Variables["orderId"] : null),
                    new JProperty("error", "Order processing failed unexpectedly"),
                    new JProperty("details", context.LastError?.Message),
                    new JProperty("requestId", context.RequestId)
                ).ToString();
            }</set-body>
        </return-response>
    </on-error>
</policies>
```

#### Example 2: Circuit Breaker Pattern

**Use Case:** Protect backend services from cascading failures

```xml
<policies>
    <inbound>
        <base />
        <!-- Check circuit breaker state -->
        <cache-lookup-value key="circuit-breaker-backend-api" variable-name="circuitState" />
        <choose>
            <when condition="@(context.Variables.ContainsKey("circuitState") &&
                              ((JObject)context.Variables["circuitState"])["state"].ToString() == "open" &&
                              DateTime.Parse(((JObject)context.Variables["circuitState"])["openUntil"].ToString()) > DateTime.UtcNow)">
                <return-response>
                    <set-status code="503" reason="Service Unavailable" />
                    <set-header name="Retry-After" exists-action="override">
                        <value>@{
                            var state = (JObject)context.Variables["circuitState"];
                            var openUntil = DateTime.Parse(state["openUntil"].ToString());
                            return ((int)(openUntil - DateTime.UtcNow).TotalSeconds).ToString();
                        }</value>
                    </set-header>
                    <set-body>@{
                        return new JObject(
                            new JProperty("error", "Service temporarily unavailable"),
                            new JProperty("reason", "Circuit breaker is open"),
                            new JProperty("retryAfter", ((JObject)context.Variables["circuitState"])["openUntil"])
                        ).ToString();
                    }</set-body>
                </return-response>
            </when>
        </choose>
    </inbound>
    <backend>
        <base />
    </backend>
    <outbound>
        <base />
        <!-- Reset failure count on success -->
        <cache-store-value key="circuit-breaker-backend-api"
                           value="@(new JObject(
                               new JProperty("state", "closed"),
                               new JProperty("failureCount", 0),
                               new JProperty("lastSuccess", DateTime.UtcNow.ToString("o"))
                           ).ToString())"
                           duration="300" />
    </outbound>
    <on-error>
        <base />
        <!-- Increment failure count and potentially open circuit -->
        <cache-lookup-value key="circuit-breaker-backend-api" variable-name="circuitState" />
        <set-variable name="failureCount" value="@{
            if (context.Variables.ContainsKey("circuitState"))
            {
                var state = JObject.Parse((string)context.Variables["circuitState"]);
                return (int)state["failureCount"] + 1;
            }
            return 1;
        }" />

        <choose>
            <when condition="@((int)context.Variables["failureCount"] >= 5)">
                <!-- Open the circuit -->
                <cache-store-value key="circuit-breaker-backend-api"
                                   value="@(new JObject(
                                       new JProperty("state", "open"),
                                       new JProperty("failureCount", context.Variables["failureCount"]),
                                       new JProperty("openUntil", DateTime.UtcNow.AddMinutes(1).ToString("o")),
                                       new JProperty("lastFailure", DateTime.UtcNow.ToString("o"))
                                   ).ToString())"
                                   duration="300" />
            </when>
            <otherwise>
                <!-- Increment failure count -->
                <cache-store-value key="circuit-breaker-backend-api"
                                   value="@(new JObject(
                                       new JProperty("state", "half-open"),
                                       new JProperty("failureCount", context.Variables["failureCount"]),
                                       new JProperty("lastFailure", DateTime.UtcNow.ToString("o"))
                                   ).ToString())"
                                   duration="300" />
            </otherwise>
        </choose>

        <return-response>
            <set-status code="502" reason="Bad Gateway" />
            <set-body>@{
                return new JObject(
                    new JProperty("error", "Backend service error"),
                    new JProperty("failureCount", context.Variables["failureCount"]),
                    new JProperty("requestId", context.RequestId)
                ).ToString();
            }</set-body>
        </return-response>
    </on-error>
</policies>
```

#### Example 3: GraphQL Federation Gateway

**Use Case:** Unified GraphQL API across multiple services

```xml
<policies>
    <inbound>
        <base />
        <set-variable name="graphqlQuery" value="@(context.Request.Body.As<JObject>(preserveContent: true))" />

        <!-- Parse query to determine which services to call -->
        <set-variable name="queryAnalysis" value="@{
            var query = (JObject)context.Variables["graphqlQuery"];
            var queryString = query["query"].ToString().ToLower();

            var services = new JArray();
            if (queryString.Contains("user") || queryString.Contains("profile"))
                services.Add("user-service");
            if (queryString.Contains("product") || queryString.Contains("catalog"))
                services.Add("product-service");
            if (queryString.Contains("order") || queryString.Contains("cart"))
                services.Add("order-service");
            if (queryString.Contains("review") || queryString.Contains("rating"))
                services.Add("review-service");

            return services;
        }" />
    </inbound>
    <backend>
        <base />
    </backend>
    <outbound>
        <base />

        <!-- Fan out to identified services -->
        <choose>
            <when condition="@(((JArray)context.Variables["queryAnalysis"]).Any(s => s.ToString() == "user-service"))">
                <send-request mode="new" response-variable-name="userServiceResponse" timeout="20" ignore-error="true">
                    <set-url>https://user-service.backend.com/graphql</set-url>
                    <set-method>POST</set-method>
                    <set-header name="Content-Type" exists-action="override">
                        <value>application/json</value>
                    </set-header>
                    <set-body>@(((JObject)context.Variables["graphqlQuery"]).ToString())</set-body>
                </send-request>
            </when>
        </choose>

        <choose>
            <when condition="@(((JArray)context.Variables["queryAnalysis"]).Any(s => s.ToString() == "product-service"))">
                <send-request mode="new" response-variable-name="productServiceResponse" timeout="20" ignore-error="true">
                    <set-url>https://product-service.backend.com/graphql</set-url>
                    <set-method>POST</set-method>
                    <set-header name="Content-Type" exists-action="override">
                        <value>application/json</value>
                    </set-header>
                    <set-body>@(((JObject)context.Variables["graphqlQuery"]).ToString())</set-body>
                </send-request>
            </when>
        </choose>

        <choose>
            <when condition="@(((JArray)context.Variables["queryAnalysis"]).Any(s => s.ToString() == "order-service"))">
                <send-request mode="new" response-variable-name="orderServiceResponse" timeout="20" ignore-error="true">
                    <set-url>https://order-service.backend.com/graphql</set-url>
                    <set-method>POST</set-method>
                    <set-header name="Content-Type" exists-action="override">
                        <value>application/json</value>
                    </set-header>
                    <set-body>@(((JObject)context.Variables["graphqlQuery"]).ToString())</set-body>
                </send-request>
            </when>
        </choose>

        <!-- Merge responses -->
        <return-response>
            <set-status code="200" reason="OK" />
            <set-header name="Content-Type" exists-action="override">
                <value>application/json</value>
            </set-header>
            <set-body>@{
                var mergedData = new JObject();
                var errors = new JArray();

                if (context.Variables.ContainsKey("userServiceResponse"))
                {
                    var response = ((IResponse)context.Variables["userServiceResponse"]);
                    if (response.StatusCode == 200)
                    {
                        var data = response.Body.As<JObject>();
                        if (data["data"] != null)
                            mergedData.Merge(data["data"]);
                        if (data["errors"] != null)
                            foreach (var error in data["errors"])
                                errors.Add(error);
                    }
                }

                if (context.Variables.ContainsKey("productServiceResponse"))
                {
                    var response = ((IResponse)context.Variables["productServiceResponse"]);
                    if (response.StatusCode == 200)
                    {
                        var data = response.Body.As<JObject>();
                        if (data["data"] != null)
                            mergedData.Merge(data["data"]);
                        if (data["errors"] != null)
                            foreach (var error in data["errors"])
                                errors.Add(error);
                    }
                }

                if (context.Variables.ContainsKey("orderServiceResponse"))
                {
                    var response = ((IResponse)context.Variables["orderServiceResponse"]);
                    if (response.StatusCode == 200)
                    {
                        var data = response.Body.As<JObject>();
                        if (data["data"] != null)
                            mergedData.Merge(data["data"]);
                        if (data["errors"] != null)
                            foreach (var error in data["errors"])
                                errors.Add(error);
                    }
                }

                var result = new JObject(
                    new JProperty("data", mergedData)
                );

                if (errors.Count > 0)
                    result.Add("errors", errors);

                return result.ToString();
            }</set-body>
        </return-response>
    </outbound>
    <on-error>
        <base />
    </on-error>
</policies>
```

---

## API Creation and Implementation

### Creating APIs in Azure APIM

#### Method 1: Import from OpenAPI Specification

**Azure CLI:**

```bash
# Create API from OpenAPI spec file
az apim api import \
    --resource-group myResourceGroup \
    --service-name myAPIM \
    --api-id my-api \
    --path /myapi \
    --specification-format OpenApi \
    --specification-path ./openapi.yaml \
    --display-name "My API" \
    --service-url https://backend.contoso.com

# Create API from OpenAPI spec URL
az apim api import \
    --resource-group myResourceGroup \
    --service-name myAPIM \
    --api-id my-api \
    --path /myapi \
    --specification-format OpenApiJson \
    --specification-url https://petstore.swagger.io/v2/swagger.json
```

**PowerShell:**

```powershell
# Import API from OpenAPI spec
$context = New-AzApiManagementContext -ResourceGroupName "myResourceGroup" -ServiceName "myAPIM"

Import-AzApiManagementApi `
    -Context $context `
    -SpecificationFormat "OpenApi" `
    -SpecificationPath "./openapi.yaml" `
    -Path "myapi" `
    -ApiId "my-api"
```

#### Method 2: Create Blank API

**Azure CLI:**

```bash
# Create blank API
az apim api create \
    --resource-group myResourceGroup \
    --service-name myAPIM \
    --api-id my-api \
    --display-name "My Custom API" \
    --path /custom \
    --service-url https://backend.contoso.com \
    --protocols https \
    --subscription-required true

# Add operation to API
az apim api operation create \
    --resource-group myResourceGroup \
    --service-name myAPIM \
    --api-id my-api \
    --operation-id get-items \
    --display-name "Get Items" \
    --method GET \
    --url-template "/items"
```

#### Method 3: ARM Template

```json
{
    "$schema": "https://schema.management.azure.com/schemas/2019-04-01/deploymentTemplate.json#",
    "contentVersion": "1.0.0.0",
    "parameters": {
        "apimServiceName": {
            "type": "string",
            "metadata": {
                "description": "Name of the API Management service"
            }
        },
        "apiName": {
            "type": "string",
            "defaultValue": "my-api",
            "metadata": {
                "description": "Name of the API"
            }
        }
    },
    "resources": [
        {
            "type": "Microsoft.ApiManagement/service/apis",
            "apiVersion": "2021-08-01",
            "name": "[concat(parameters('apimServiceName'), '/', parameters('apiName'))]",
            "properties": {
                "displayName": "My API",
                "description": "Sample API created via ARM template",
                "serviceUrl": "https://backend.contoso.com",
                "path": "myapi",
                "protocols": [
                    "https"
                ],
                "subscriptionRequired": true,
                "subscriptionKeyParameterNames": {
                    "header": "Ocp-Apim-Subscription-Key",
                    "query": "subscription-key"
                }
            }
        },
        {
            "type": "Microsoft.ApiManagement/service/apis/operations",
            "apiVersion": "2021-08-01",
            "name": "[concat(parameters('apimServiceName'), '/', parameters('apiName'), '/get-items')]",
            "dependsOn": [
                "[resourceId('Microsoft.ApiManagement/service/apis', parameters('apimServiceName'), parameters('apiName'))]"
            ],
            "properties": {
                "displayName": "Get Items",
                "method": "GET",
                "urlTemplate": "/items",
                "description": "Retrieves all items",
                "responses": [
                    {
                        "statusCode": 200,
                        "description": "Success"
                    }
                ]
            }
        },
        {
            "type": "Microsoft.ApiManagement/service/apis/policies",
            "apiVersion": "2021-08-01",
            "name": "[concat(parameters('apimServiceName'), '/', parameters('apiName'), '/policy')]",
            "dependsOn": [
                "[resourceId('Microsoft.ApiManagement/service/apis', parameters('apimServiceName'), parameters('apiName'))]"
            ],
            "properties": {
                "value": "<policies>\r\n    <inbound>\r\n        <base />\r\n        <rate-limit calls=\"100\" renewal-period=\"60\" />\r\n    </inbound>\r\n    <backend>\r\n        <base />\r\n    </backend>\r\n    <outbound>\r\n        <base />\r\n    </outbound>\r\n    <on-error>\r\n        <base />\r\n    </on-error>\r\n</policies>",
                "format": "xml"
            }
        }
    ]
}
```

### API Versioning Strategies

#### URL Path Versioning

```yaml
# Version 1
paths:
  /v1/customers:
    get:
      summary: Get customers (v1)

# Version 2
paths:
  /v2/customers:
    get:
      summary: Get customers (v2)
```

**APIM Configuration:**

```bash
# Create v1 API
az apim api create \
    --api-id customers-v1 \
    --path /v1/customers \
    --api-version v1 \
    --api-version-set-id customers-version-set

# Create v2 API
az apim api create \
    --api-id customers-v2 \
    --path /v2/customers \
    --api-version v2 \
    --api-version-set-id customers-version-set
```

#### Header Versioning

```xml
<policies>
    <inbound>
        <base />
        <set-variable name="apiVersion" value="@(context.Request.Headers.GetValueOrDefault("Api-Version", "1.0"))" />
        <choose>
            <when condition="@(context.Variables.GetValueOrDefault<string>("apiVersion") == "2.0")">
                <set-backend-service base-url="https://api-v2.backend.com" />
            </when>
            <otherwise>
                <set-backend-service base-url="https://api-v1.backend.com" />
            </otherwise>
        </choose>
    </inbound>
</policies>
```

#### Query Parameter Versioning

```xml
<policies>
    <inbound>
        <base />
        <set-variable name="apiVersion" value="@(context.Request.Url.Query.GetValueOrDefault("api-version", "1.0"))" />
        <choose>
            <when condition="@(context.Variables.GetValueOrDefault<string>("apiVersion") == "2.0")">
                <rewrite-uri template="@("/v2" + context.Request.Url.Path)" copy-unmatched-params="true" />
            </when>
        </choose>
    </inbound>
</policies>
```

---

## Testing Strategies

### Unit Testing Policies

**Testing Framework Setup (C#):**

```csharp
using Microsoft.VisualStudio.TestTools.UnitTesting;
using System.Net.Http;
using System.Threading.Tasks;

[TestClass]
public class ApiPolicyTests
{
    private readonly HttpClient _client;
    private readonly string _apimUrl = "https://myapim.azure-api.net";
    private readonly string _subscriptionKey = "your-subscription-key";

    public ApiPolicyTests()
    {
        _client = new HttpClient();
        _client.DefaultRequestHeaders.Add("Ocp-Apim-Subscription-Key", _subscriptionKey);
    }

    [TestMethod]
    public async Task HealthEndpoint_ReturnsOk()
    {
        // Arrange
        var url = $"{_apimUrl}/health";

        // Act
        var response = await _client.GetAsync(url);

        // Assert
        Assert.AreEqual(System.Net.HttpStatusCode.OK, response.StatusCode);
        var content = await response.Content.ReadAsStringAsync();
        Assert.IsTrue(content.Contains("healthy"));
    }

    [TestMethod]
    public async Task RateLimiting_EnforcesLimit()
    {
        // Arrange
        var url = $"{_apimUrl}/limited-endpoint";
        var successCount = 0;
        var rateLimitedCount = 0;

        // Act - Send more requests than the rate limit
        for (int i = 0; i < 15; i++)
        {
            var response = await _client.GetAsync(url);
            if (response.StatusCode == System.Net.HttpStatusCode.OK)
                successCount++;
            else if (response.StatusCode == System.Net.HttpStatusCode.TooManyRequests)
                rateLimitedCount++;
        }

        // Assert
        Assert.IsTrue(rateLimitedCount > 0, "Rate limiting should be enforced");
        Assert.IsTrue(successCount <= 10, "Should not exceed rate limit");
    }

    [TestMethod]
    public async Task JwtValidation_RejectsInvalidToken()
    {
        // Arrange
        var url = $"{_apimUrl}/secure-endpoint";
        _client.DefaultRequestHeaders.Authorization =
            new System.Net.Http.Headers.AuthenticationHeaderValue("Bearer", "invalid-token");

        // Act
        var response = await _client.GetAsync(url);

        // Assert
        Assert.AreEqual(System.Net.HttpStatusCode.Unauthorized, response.StatusCode);
    }

    [TestMethod]
    public async Task CachingPolicy_ReturnsCachedResponse()
    {
        // Arrange
        var url = $"{_apimUrl}/cached-endpoint";

        // Act
        var response1 = await _client.GetAsync(url);
        var cacheStatus1 = response1.Headers.GetValues("X-Cache-Status").FirstOrDefault();

        // Small delay to ensure cache is populated
        await Task.Delay(100);

        var response2 = await _client.GetAsync(url);
        var cacheStatus2 = response2.Headers.GetValues("X-Cache-Status").FirstOrDefault();

        // Assert
        Assert.AreEqual("MISS", cacheStatus1);
        Assert.AreEqual("HIT", cacheStatus2);
    }
}
```

### Postman Collection for API Testing

```json
{
    "info": {
        "name": "Azure APIM API Tests",
        "schema": "https://schema.getpostman.com/json/collection/v2.1.0/collection.json"
    },
    "variable": [
        {
            "key": "baseUrl",
            "value": "https://myapim.azure-api.net"
        },
        {
            "key": "subscriptionKey",
            "value": "your-subscription-key"
        }
    ],
    "item": [
        {
            "name": "Health Check",
            "request": {
                "method": "GET",
                "header": [
                    {
                        "key": "Ocp-Apim-Subscription-Key",
                        "value": "{{subscriptionKey}}"
                    }
                ],
                "url": {
                    "raw": "{{baseUrl}}/health",
                    "host": ["{{baseUrl}}"],
                    "path": ["health"]
                }
            },
            "event": [
                {
                    "listen": "test",
                    "script": {
                        "exec": [
                            "pm.test('Status code is 200', function () {",
                            "    pm.response.to.have.status(200);",
                            "});",
                            "",
                            "pm.test('Response contains healthy status', function () {",
                            "    var jsonData = pm.response.json();",
                            "    pm.expect(jsonData.status).to.eql('healthy');",
                            "});"
                        ]
                    }
                }
            ]
        },
        {
            "name": "Create Order",
            "request": {
                "method": "POST",
                "header": [
                    {
                        "key": "Ocp-Apim-Subscription-Key",
                        "value": "{{subscriptionKey}}"
                    },
                    {
                        "key": "Content-Type",
                        "value": "application/json"
                    }
                ],
                "body": {
                    "mode": "raw",
                    "raw": "{\n    \"customerId\": \"cust-123\",\n    \"items\": [\n        {\n            \"productId\": \"prod-456\",\n            \"quantity\": 2,\n            \"price\": 29.99\n        }\n    ],\n    \"paymentMethod\": {\n        \"type\": \"credit_card\",\n        \"token\": \"tok_visa\"\n    },\n    \"shippingAddress\": {\n        \"street\": \"123 Main St\",\n        \"city\": \"Seattle\",\n        \"country\": \"USA\",\n        \"postalCode\": \"98101\"\n    }\n}"
                },
                "url": {
                    "raw": "{{baseUrl}}/orders",
                    "host": ["{{baseUrl}}"],
                    "path": ["orders"]
                }
            },
            "event": [
                {
                    "listen": "test",
                    "script": {
                        "exec": [
                            "pm.test('Status code is 201', function () {",
                            "    pm.response.to.have.status(201);",
                            "});",
                            "",
                            "pm.test('Response contains orderId', function () {",
                            "    var jsonData = pm.response.json();",
                            "    pm.expect(jsonData).to.have.property('orderId');",
                            "    pm.environment.set('orderId', jsonData.orderId);",
                            "});",
                            "",
                            "pm.test('Order status is confirmed', function () {",
                            "    var jsonData = pm.response.json();",
                            "    pm.expect(jsonData.status).to.eql('confirmed');",
                            "});"
                        ]
                    }
                }
            ]
        },
        {
            "name": "Get Customer Profile",
            "request": {
                "method": "GET",
                "header": [
                    {
                        "key": "Ocp-Apim-Subscription-Key",
                        "value": "{{subscriptionKey}}"
                    },
                    {
                        "key": "Authorization",
                        "value": "Bearer {{accessToken}}"
                    }
                ],
                "url": {
                    "raw": "{{baseUrl}}/customers/{{customerId}}/profile",
                    "host": ["{{baseUrl}}"],
                    "path": ["customers", "{{customerId}}", "profile"]
                }
            },
            "event": [
                {
                    "listen": "test",
                    "script": {
                        "exec": [
                            "pm.test('Status code is 200', function () {",
                            "    pm.response.to.have.status(200);",
                            "});",
                            "",
                            "pm.test('Response contains all profile sections', function () {",
                            "    var jsonData = pm.response.json();",
                            "    pm.expect(jsonData).to.have.property('personalInfo');",
                            "    pm.expect(jsonData).to.have.property('accountInfo');",
                            "    pm.expect(jsonData).to.have.property('preferences');",
                            "});"
                        ]
                    }
                }
            ]
        }
    ]
}
```

### Load Testing with JMeter

**JMeter Test Plan (XML):**

```xml
<?xml version="1.0" encoding="UTF-8"?>
<jmeterTestPlan version="1.2" properties="5.0">
  <hashTree>
    <TestPlan guiclass="TestPlanGui" testclass="TestPlan" testname="APIM Load Test">
      <elementProp name="TestPlan.user_defined_variables" elementType="Arguments">
        <collectionProp name="Arguments.arguments">
          <elementProp name="BASE_URL" elementType="Argument">
            <stringProp name="Argument.name">BASE_URL</stringProp>
            <stringProp name="Argument.value">myapim.azure-api.net</stringProp>
          </elementProp>
          <elementProp name="SUBSCRIPTION_KEY" elementType="Argument">
            <stringProp name="Argument.name">SUBSCRIPTION_KEY</stringProp>
            <stringProp name="Argument.value">${__P(subscriptionKey)}</stringProp>
          </elementProp>
        </collectionProp>
      </elementProp>
    </TestPlan>
    <hashTree>
      <ThreadGroup guiclass="ThreadGroupGui" testclass="ThreadGroup" testname="API Load Test">
        <intProp name="ThreadGroup.num_threads">100</intProp>
        <intProp name="ThreadGroup.ramp_time">60</intProp>
        <longProp name="ThreadGroup.duration">300</longProp>
        <boolProp name="ThreadGroup.scheduler">true</boolProp>
      </ThreadGroup>
      <hashTree>
        <HTTPSamplerProxy guiclass="HttpTestSampleGui" testclass="HTTPSamplerProxy" testname="Health Check">
          <stringProp name="HTTPSampler.domain">${BASE_URL}</stringProp>
          <stringProp name="HTTPSampler.port">443</stringProp>
          <stringProp name="HTTPSampler.protocol">https</stringProp>
          <stringProp name="HTTPSampler.path">/health</stringProp>
          <stringProp name="HTTPSampler.method">GET</stringProp>
          <elementProp name="HTTPsampler.Arguments" elementType="Arguments"/>
        </HTTPSamplerProxy>
        <hashTree>
          <HeaderManager guiclass="HeaderPanel" testclass="HeaderManager" testname="HTTP Headers">
            <collectionProp name="HeaderManager.headers">
              <elementProp name="" elementType="Header">
                <stringProp name="Header.name">Ocp-Apim-Subscription-Key</stringProp>
                <stringProp name="Header.value">${SUBSCRIPTION_KEY}</stringProp>
              </elementProp>
            </collectionProp>
          </HeaderManager>
          <ResponseAssertion guiclass="AssertionGui" testclass="ResponseAssertion" testname="Assert 200 OK">
            <collectionProp name="Asserion.test_strings">
              <stringProp name="">200</stringProp>
            </collectionProp>
            <intProp name="Assertion.test_type">8</intProp>
            <stringProp name="Assertion.test_field">Assertion.response_code</stringProp>
          </ResponseAssertion>
        </hashTree>
        <ResultCollector guiclass="SummaryReport" testclass="ResultCollector" testname="Summary Report">
          <boolProp name="ResultCollector.error_logging">false</boolProp>
          <stringProp name="filename">results.jtl</stringProp>
        </ResultCollector>
      </hashTree>
    </hashTree>
  </hashTree>
</jmeterTestPlan>
```

### Contract Testing with Pact

**Consumer Test (JavaScript):**

```javascript
const { Pact } = require('@pact-foundation/pact');
const { like, eachLike } = require('@pact-foundation/pact').Matchers;
const axios = require('axios');

describe('Customer API Contract', () => {
    const provider = new Pact({
        consumer: 'CustomerPortal',
        provider: 'CustomerAPI',
        port: 1234,
        log: './logs/pact.log',
        dir: './pacts'
    });

    beforeAll(() => provider.setup());
    afterAll(() => provider.finalize());
    afterEach(() => provider.verify());

    describe('GET /customers/{id}', () => {
        it('returns customer details', async () => {
            // Arrange
            await provider.addInteraction({
                state: 'customer exists',
                uponReceiving: 'a request for customer details',
                withRequest: {
                    method: 'GET',
                    path: '/customers/123',
                    headers: {
                        'Accept': 'application/json',
                        'Ocp-Apim-Subscription-Key': like('subscription-key')
                    }
                },
                willRespondWith: {
                    status: 200,
                    headers: {
                        'Content-Type': 'application/json'
                    },
                    body: {
                        customerId: like('123'),
                        name: like('John Doe'),
                        email: like('john@example.com'),
                        orders: eachLike({
                            orderId: like('ord-456'),
                            total: like(99.99)
                        })
                    }
                }
            });

            // Act
            const response = await axios.get('http://localhost:1234/customers/123', {
                headers: {
                    'Accept': 'application/json',
                    'Ocp-Apim-Subscription-Key': 'test-key'
                }
            });

            // Assert
            expect(response.status).toBe(200);
            expect(response.data).toHaveProperty('customerId');
            expect(response.data).toHaveProperty('name');
            expect(response.data).toHaveProperty('email');
        });
    });
});
```

---

## API Policies

### Security Policies

#### JWT Token Validation with Role-Based Access

```xml
<policies>
    <inbound>
        <base />

        <!-- Validate JWT Token -->
        <validate-jwt header-name="Authorization"
                      failed-validation-httpcode="401"
                      failed-validation-error-message="Unauthorized. Invalid or missing token."
                      require-expiration-time="true"
                      require-scheme="Bearer">
            <openid-config url="https://login.microsoftonline.com/{tenant-id}/v2.0/.well-known/openid-configuration" />
            <audiences>
                <audience>api://my-api</audience>
            </audiences>
            <issuers>
                <issuer>https://login.microsoftonline.com/{tenant-id}/v2.0</issuer>
            </issuers>
            <required-claims>
                <claim name="roles" match="any">
                    <value>API.Read</value>
                    <value>API.Write</value>
                    <value>API.Admin</value>
                </claim>
            </required-claims>
        </validate-jwt>

        <!-- Extract claims for downstream use -->
        <set-variable name="userRoles" value="@(context.Request.Headers.GetValueOrDefault("Authorization","").Split(' ')[1].AsJwt()?.Claims.GetValueOrDefault("roles", ""))" />
        <set-variable name="userId" value="@(context.Request.Headers.GetValueOrDefault("Authorization","").Split(' ')[1].AsJwt()?.Claims.GetValueOrDefault("oid", ""))" />

        <!-- Role-based access control -->
        <choose>
            <when condition="@(context.Request.Method == "DELETE" && !context.Variables.GetValueOrDefault<string>("userRoles").Contains("API.Admin"))">
                <return-response>
                    <set-status code="403" reason="Forbidden" />
                    <set-body>@{
                        return new JObject(
                            new JProperty("error", "Insufficient permissions"),
                            new JProperty("message", "Admin role required for delete operations")
                        ).ToString();
                    }</set-body>
                </return-response>
            </when>
            <when condition="@(context.Request.Method == "POST" && !context.Variables.GetValueOrDefault<string>("userRoles").Contains("API.Write") && !context.Variables.GetValueOrDefault<string>("userRoles").Contains("API.Admin"))">
                <return-response>
                    <set-status code="403" reason="Forbidden" />
                    <set-body>@{
                        return new JObject(
                            new JProperty("error", "Insufficient permissions"),
                            new JProperty("message", "Write role required for create operations")
                        ).ToString();
                    }</set-body>
                </return-response>
            </when>
        </choose>

        <!-- Pass user context to backend -->
        <set-header name="X-User-Id" exists-action="override">
            <value>@((string)context.Variables["userId"])</value>
        </set-header>
        <set-header name="X-User-Roles" exists-action="override">
            <value>@((string)context.Variables["userRoles"])</value>
        </set-header>
    </inbound>
</policies>
```

#### API Key Validation with Custom Header

```xml
<policies>
    <inbound>
        <base />

        <!-- Check for API key in custom header -->
        <set-variable name="apiKey" value="@(context.Request.Headers.GetValueOrDefault("X-API-Key", ""))" />

        <choose>
            <when condition="@(string.IsNullOrEmpty((string)context.Variables["apiKey"]))">
                <return-response>
                    <set-status code="401" reason="Unauthorized" />
                    <set-body>{"error": "API key is required in X-API-Key header"}</set-body>
                </return-response>
            </when>
        </choose>

        <!-- Validate API key against named value or cache -->
        <cache-lookup-value key="@("apikey-" + context.Variables["apiKey"])" variable-name="keyMetadata" />

        <choose>
            <when condition="@(!context.Variables.ContainsKey("keyMetadata"))">
                <!-- Look up in backend if not cached -->
                <send-request mode="new" response-variable-name="keyValidation" timeout="10">
                    <set-url>@($"https://auth-service.backend.com/validate-key/{context.Variables["apiKey"]}")</set-url>
                    <set-method>GET</set-method>
                </send-request>

                <choose>
                    <when condition="@(((IResponse)context.Variables["keyValidation"]).StatusCode != 200)">
                        <return-response>
                            <set-status code="401" reason="Unauthorized" />
                            <set-body>{"error": "Invalid API key"}</set-body>
                        </return-response>
                    </when>
                    <otherwise>
                        <!-- Cache the valid key metadata -->
                        <cache-store-value key="@("apikey-" + context.Variables["apiKey"])"
                                           value="@(((IResponse)context.Variables["keyValidation"]).Body.As<string>())"
                                           duration="3600" />
                        <set-variable name="keyMetadata" value="@(((IResponse)context.Variables["keyValidation"]).Body.As<string>())" />
                    </otherwise>
                </choose>
            </when>
        </choose>

        <!-- Set headers from key metadata -->
        <set-header name="X-Client-Id" exists-action="override">
            <value>@{
                var metadata = JObject.Parse((string)context.Variables["keyMetadata"]);
                return metadata["clientId"]?.ToString() ?? "";
            }</value>
        </set-header>
    </inbound>
</policies>
```

#### IP Filtering

```xml
<policies>
    <inbound>
        <base />

        <!-- IP whitelist for admin endpoints -->
        <choose>
            <when condition="@(context.Request.Url.Path.Contains("/admin"))">
                <ip-filter action="allow">
                    <address-range from="10.0.0.0" to="10.0.0.255" />
                    <address>52.168.1.100</address>
                    <address>52.168.1.101</address>
                </ip-filter>
            </when>
        </choose>

        <!-- Block known malicious IPs -->
        <ip-filter action="forbid">
            <address-range from="192.168.100.0" to="192.168.100.255" />
        </ip-filter>

        <!-- Log client IP for audit -->
        <set-header name="X-Forwarded-For" exists-action="append">
            <value>@(context.Request.IpAddress)</value>
        </set-header>
    </inbound>
</policies>
```

#### Mutual TLS (mTLS)

```xml
<policies>
    <inbound>
        <base />

        <!-- Validate client certificate -->
        <choose>
            <when condition="@(context.Request.Certificate == null)">
                <return-response>
                    <set-status code="403" reason="Forbidden" />
                    <set-body>{"error": "Client certificate required"}</set-body>
                </return-response>
            </when>
            <when condition="@(!context.Request.Certificate.Verify())">
                <return-response>
                    <set-status code="403" reason="Forbidden" />
                    <set-body>{"error": "Invalid client certificate"}</set-body>
                </return-response>
            </when>
        </choose>

        <!-- Check certificate thumbprint -->
        <choose>
            <when condition="@(!{{allowed-thumbprints}}.Contains(context.Request.Certificate.Thumbprint))">
                <return-response>
                    <set-status code="403" reason="Forbidden" />
                    <set-body>{"error": "Certificate not authorized"}</set-body>
                </return-response>
            </when>
        </choose>

        <!-- Extract certificate info for logging -->
        <set-variable name="clientCertSubject" value="@(context.Request.Certificate.Subject)" />
        <set-variable name="clientCertIssuer" value="@(context.Request.Certificate.Issuer)" />

        <set-header name="X-Client-Cert-Subject" exists-action="override">
            <value>@((string)context.Variables["clientCertSubject"])</value>
        </set-header>
    </inbound>
</policies>
```

### Rate Limiting and Throttling

#### Basic Rate Limiting

```xml
<policies>
    <inbound>
        <base />

        <!-- Rate limit by subscription key -->
        <rate-limit-by-key calls="100"
                          renewal-period="60"
                          counter-key="@(context.Subscription.Id)"
                          increment-condition="@(context.Response.StatusCode >= 200 && context.Response.StatusCode < 400)" />

        <!-- Additional rate limit by IP for unauthenticated endpoints -->
        <rate-limit-by-key calls="20"
                          renewal-period="60"
                          counter-key="@(context.Request.IpAddress)" />
    </inbound>
    <outbound>
        <base />

        <!-- Add rate limit headers -->
        <set-header name="X-RateLimit-Limit" exists-action="override">
            <value>100</value>
        </set-header>
        <set-header name="X-RateLimit-Remaining" exists-action="override">
            <value>@(context.Variables.GetValueOrDefault<int>("remainingCalls", 100).ToString())</value>
        </set-header>
    </outbound>
</policies>
```

#### Tiered Rate Limiting

```xml
<policies>
    <inbound>
        <base />

        <!-- Get subscription tier -->
        <set-variable name="tier" value="@(context.Subscription?.Name?.ToLower() ?? "free")" />

        <!-- Apply tier-specific rate limits -->
        <choose>
            <when condition="@(((string)context.Variables["tier"]).Contains("enterprise"))">
                <rate-limit-by-key calls="10000" renewal-period="60" counter-key="@(context.Subscription.Id)" />
                <quota-by-key calls="1000000" renewal-period="2592000" counter-key="@(context.Subscription.Id)" />
            </when>
            <when condition="@(((string)context.Variables["tier"]).Contains("professional"))">
                <rate-limit-by-key calls="1000" renewal-period="60" counter-key="@(context.Subscription.Id)" />
                <quota-by-key calls="100000" renewal-period="2592000" counter-key="@(context.Subscription.Id)" />
            </when>
            <when condition="@(((string)context.Variables["tier"]).Contains("basic"))">
                <rate-limit-by-key calls="100" renewal-period="60" counter-key="@(context.Subscription.Id)" />
                <quota-by-key calls="10000" renewal-period="2592000" counter-key="@(context.Subscription.Id)" />
            </when>
            <otherwise>
                <!-- Free tier -->
                <rate-limit-by-key calls="10" renewal-period="60" counter-key="@(context.Subscription?.Id ?? context.Request.IpAddress)" />
                <quota-by-key calls="1000" renewal-period="2592000" counter-key="@(context.Subscription?.Id ?? context.Request.IpAddress)" />
            </otherwise>
        </choose>
    </inbound>
</policies>
```

### Caching Policies

#### Response Caching with Vary Headers

```xml
<policies>
    <inbound>
        <base />

        <!-- Cache lookup -->
        <cache-lookup vary-by-developer="true"
                      vary-by-developer-groups="true"
                      downstream-caching-type="public"
                      must-revalidate="false"
                      caching-type="prefer-external">
            <vary-by-header>Accept</vary-by-header>
            <vary-by-header>Accept-Language</vary-by-header>
            <vary-by-query-parameter>filter</vary-by-query-parameter>
            <vary-by-query-parameter>page</vary-by-query-parameter>
        </cache-lookup>
    </inbound>
    <outbound>
        <base />

        <!-- Store in cache -->
        <cache-store duration="300" cache-response="true" />

        <!-- Set cache control headers -->
        <set-header name="Cache-Control" exists-action="override">
            <value>public, max-age=300</value>
        </set-header>
    </outbound>
</policies>
```

#### Conditional Caching

```xml
<policies>
    <inbound>
        <base />

        <!-- Only cache GET requests -->
        <choose>
            <when condition="@(context.Request.Method == "GET")">
                <cache-lookup vary-by-developer="false" vary-by-developer-groups="false">
                    <vary-by-query-parameter>*</vary-by-query-parameter>
                </cache-lookup>
            </when>
        </choose>
    </inbound>
    <outbound>
        <base />

        <!-- Cache based on response status and cache-control header from backend -->
        <choose>
            <when condition="@(context.Request.Method == "GET" &&
                              context.Response.StatusCode == 200 &&
                              !context.Response.Headers.GetValueOrDefault("Cache-Control", "").Contains("no-cache"))">
                <cache-store duration="@{
                    var cacheControl = context.Response.Headers.GetValueOrDefault("Cache-Control", "");
                    var maxAgeMatch = System.Text.RegularExpressions.Regex.Match(cacheControl, @"max-age=(\d+)");
                    return maxAgeMatch.Success ? int.Parse(maxAgeMatch.Groups[1].Value) : 300;
                }" />
            </when>
        </choose>
    </outbound>
</policies>
```

### CORS Policy

```xml
<policies>
    <inbound>
        <base />

        <cors allow-credentials="true">
            <allowed-origins>
                <origin>https://app.contoso.com</origin>
                <origin>https://admin.contoso.com</origin>
                <origin>http://localhost:3000</origin>
            </allowed-origins>
            <allowed-methods preflight-result-max-age="300">
                <method>GET</method>
                <method>POST</method>
                <method>PUT</method>
                <method>DELETE</method>
                <method>PATCH</method>
                <method>OPTIONS</method>
            </allowed-methods>
            <allowed-headers>
                <header>Authorization</header>
                <header>Content-Type</header>
                <header>X-Requested-With</header>
                <header>X-API-Key</header>
            </allowed-headers>
            <expose-headers>
                <header>X-RateLimit-Limit</header>
                <header>X-RateLimit-Remaining</header>
                <header>X-Request-Id</header>
            </expose-headers>
        </cors>
    </inbound>
</policies>
```

---

## Vendor Access Configuration

### Creating Products for External Vendors

**Azure CLI:**

```bash
# Create a product for vendor access
az apim product create \
    --resource-group myResourceGroup \
    --service-name myAPIM \
    --product-id vendor-basic \
    --display-name "Vendor Basic Access" \
    --description "Basic API access for approved vendors" \
    --subscription-required true \
    --approval-required true \
    --subscriptions-limit 5 \
    --state published \
    --legal-terms "Terms and conditions for vendor API usage..."

# Add APIs to the product
az apim product api add \
    --resource-group myResourceGroup \
    --service-name myAPIM \
    --product-id vendor-basic \
    --api-id customer-api

az apim product api add \
    --resource-group myResourceGroup \
    --service-name myAPIM \
    --product-id vendor-basic \
    --api-id order-api

# Create product policy with vendor-specific limits
az apim product policy create \
    --resource-group myResourceGroup \
    --service-name myAPIM \
    --product-id vendor-basic \
    --policy-format xml \
    --value '<policies>
        <inbound>
            <base />
            <rate-limit calls="100" renewal-period="60" />
            <quota calls="10000" renewal-period="604800" />
            <set-header name="X-Vendor-Product" exists-action="override">
                <value>basic</value>
            </set-header>
        </inbound>
        <backend>
            <base />
        </backend>
        <outbound>
            <base />
        </outbound>
        <on-error>
            <base />
        </on-error>
    </policies>'
```

### Vendor Subscription Management

```bash
# Create subscription for a vendor
az apim subscription create \
    --resource-group myResourceGroup \
    --service-name myAPIM \
    --subscription-id vendor-acme-sub \
    --display-name "ACME Corporation Subscription" \
    --scope /products/vendor-basic \
    --state active

# Get subscription keys
az apim subscription show \
    --resource-group myResourceGroup \
    --service-name myAPIM \
    --subscription-id vendor-acme-sub \
    --query "{primaryKey: primaryKey, secondaryKey: secondaryKey}"

# Regenerate subscription key
az apim subscription regenerate-key \
    --resource-group myResourceGroup \
    --service-name myAPIM \
    --subscription-id vendor-acme-sub \
    --key-type primary
```

### OAuth 2.0 Configuration for Vendors

**Authorization Server Setup:**

```bash
# Create OAuth 2.0 authorization server
az apim authorizationserver create \
    --resource-group myResourceGroup \
    --service-name myAPIM \
    --name vendor-oauth \
    --display-name "Vendor OAuth Server" \
    --client-registration-endpoint "https://portal.contoso.com/register" \
    --authorization-endpoint "https://login.microsoftonline.com/{tenant}/oauth2/v2.0/authorize" \
    --token-endpoint "https://login.microsoftonline.com/{tenant}/oauth2/v2.0/token" \
    --client-id "your-client-id" \
    --client-secret "your-client-secret" \
    --grant-types "authorizationCode clientCredentials" \
    --authorization-methods POST \
    --bearer-token-sending-methods authorizationHeader \
    --default-scope "api://your-api/.default"
```

**Client Credentials Flow Policy:**

```xml
<policies>
    <inbound>
        <base />

        <!-- Validate OAuth 2.0 token for vendors -->
        <validate-jwt header-name="Authorization"
                      failed-validation-httpcode="401"
                      require-scheme="Bearer">
            <openid-config url="https://login.microsoftonline.com/{tenant}/v2.0/.well-known/openid-configuration" />
            <audiences>
                <audience>api://vendor-api</audience>
            </audiences>
            <required-claims>
                <claim name="azp" match="all">
                    <value>{{approved-vendor-client-ids}}</value>
                </claim>
            </required-claims>
        </validate-jwt>

        <!-- Extract vendor information from token -->
        <set-variable name="vendorAppId" value="@{
            var token = context.Request.Headers.GetValueOrDefault("Authorization", "").Split(' ')[1];
            var jwt = token.AsJwt();
            return jwt?.Claims.GetValueOrDefault("azp", "") ?? "";
        }" />

        <!-- Look up vendor metadata -->
        <cache-lookup-value key="@("vendor-" + context.Variables["vendorAppId"])" variable-name="vendorMetadata" />

        <choose>
            <when condition="@(!context.Variables.ContainsKey("vendorMetadata"))">
                <send-request mode="new" response-variable-name="vendorLookup" timeout="10">
                    <set-url>@($"https://vendor-service.backend.com/vendors/{context.Variables["vendorAppId"]}")</set-url>
                    <set-method>GET</set-method>
                </send-request>
                <cache-store-value key="@("vendor-" + context.Variables["vendorAppId"])"
                                   value="@(((IResponse)context.Variables["vendorLookup"]).Body.As<string>())"
                                   duration="3600" />
                <set-variable name="vendorMetadata" value="@(((IResponse)context.Variables["vendorLookup"]).Body.As<string>())" />
            </when>
        </choose>

        <!-- Set vendor context headers -->
        <set-header name="X-Vendor-Id" exists-action="override">
            <value>@{
                var metadata = JObject.Parse((string)context.Variables["vendorMetadata"]);
                return metadata["vendorId"]?.ToString() ?? "";
            }</value>
        </set-header>
        <set-header name="X-Vendor-Tier" exists-action="override">
            <value>@{
                var metadata = JObject.Parse((string)context.Variables["vendorMetadata"]);
                return metadata["tier"]?.ToString() ?? "basic";
            }</value>
        </set-header>
    </inbound>
</policies>
```

### Vendor Onboarding Workflow

**ARM Template for Vendor Setup:**

```json
{
    "$schema": "https://schema.management.azure.com/schemas/2019-04-01/deploymentTemplate.json#",
    "contentVersion": "1.0.0.0",
    "parameters": {
        "apimServiceName": {
            "type": "string"
        },
        "vendorName": {
            "type": "string"
        },
        "vendorEmail": {
            "type": "string"
        },
        "vendorTier": {
            "type": "string",
            "allowedValues": ["basic", "professional", "enterprise"],
            "defaultValue": "basic"
        }
    },
    "variables": {
        "vendorId": "[toLower(replace(parameters('vendorName'), ' ', '-'))]",
        "productId": "[concat('vendor-', parameters('vendorTier'))]"
    },
    "resources": [
        {
            "type": "Microsoft.ApiManagement/service/users",
            "apiVersion": "2021-08-01",
            "name": "[concat(parameters('apimServiceName'), '/', variables('vendorId'))]",
            "properties": {
                "firstName": "[parameters('vendorName')]",
                "lastName": "API User",
                "email": "[parameters('vendorEmail')]",
                "state": "active",
                "note": "[concat('Vendor account for ', parameters('vendorName'))]"
            }
        },
        {
            "type": "Microsoft.ApiManagement/service/subscriptions",
            "apiVersion": "2021-08-01",
            "name": "[concat(parameters('apimServiceName'), '/', variables('vendorId'), '-subscription')]",
            "dependsOn": [
                "[resourceId('Microsoft.ApiManagement/service/users', parameters('apimServiceName'), variables('vendorId'))]"
            ],
            "properties": {
                "scope": "[resourceId('Microsoft.ApiManagement/service/products', parameters('apimServiceName'), variables('productId'))]",
                "displayName": "[concat(parameters('vendorName'), ' Subscription')]",
                "state": "active",
                "ownerId": "[resourceId('Microsoft.ApiManagement/service/users', parameters('apimServiceName'), variables('vendorId'))]"
            }
        },
        {
            "type": "Microsoft.ApiManagement/service/namedValues",
            "apiVersion": "2021-08-01",
            "name": "[concat(parameters('apimServiceName'), '/vendor-', variables('vendorId'), '-config')]",
            "properties": {
                "displayName": "[concat('vendor-', variables('vendorId'), '-config')]",
                "value": "[concat('{\"vendorId\":\"', variables('vendorId'), '\",\"tier\":\"', parameters('vendorTier'), '\",\"email\":\"', parameters('vendorEmail'), '\"}')]",
                "secret": false
            }
        }
    ],
    "outputs": {
        "vendorId": {
            "type": "string",
            "value": "[variables('vendorId')]"
        },
        "subscriptionId": {
            "type": "string",
            "value": "[concat(variables('vendorId'), '-subscription')]"
        }
    }
}
```

### Vendor Usage Analytics

```xml
<policies>
    <inbound>
        <base />

        <!-- Log vendor API usage to Event Hub -->
        <log-to-eventhub logger-id="vendor-analytics-logger">@{
            var vendorId = context.Request.Headers.GetValueOrDefault("X-Vendor-Id", "unknown");
            var vendorTier = context.Request.Headers.GetValueOrDefault("X-Vendor-Tier", "unknown");

            return new JObject(
                new JProperty("eventType", "ApiRequest"),
                new JProperty("timestamp", DateTime.UtcNow.ToString("o")),
                new JProperty("vendorId", vendorId),
                new JProperty("vendorTier", vendorTier),
                new JProperty("apiId", context.Api.Id),
                new JProperty("operationId", context.Operation.Id),
                new JProperty("method", context.Request.Method),
                new JProperty("path", context.Request.Url.Path),
                new JProperty("subscriptionId", context.Subscription?.Id),
                new JProperty("requestId", context.RequestId),
                new JProperty("clientIp", context.Request.IpAddress)
            ).ToString();
        }</log-to-eventhub>
    </inbound>
    <outbound>
        <base />

        <!-- Log response details -->
        <log-to-eventhub logger-id="vendor-analytics-logger">@{
            var vendorId = context.Request.Headers.GetValueOrDefault("X-Vendor-Id", "unknown");

            return new JObject(
                new JProperty("eventType", "ApiResponse"),
                new JProperty("timestamp", DateTime.UtcNow.ToString("o")),
                new JProperty("vendorId", vendorId),
                new JProperty("requestId", context.RequestId),
                new JProperty("statusCode", context.Response.StatusCode),
                new JProperty("responseTime", context.Elapsed.TotalMilliseconds),
                new JProperty("responseSize", context.Response.Body?.As<string>()?.Length ?? 0)
            ).ToString();
        }</log-to-eventhub>
    </outbound>
</policies>
```

---

## Data Lake Integration

### Event Hub Logging for Analytics

**Create Event Hub Logger:**

```bash
# Create Event Hub namespace
az eventhubs namespace create \
    --resource-group myResourceGroup \
    --name apim-analytics-hub \
    --location eastus \
    --sku Standard

# Create Event Hub
az eventhubs eventhub create \
    --resource-group myResourceGroup \
    --namespace-name apim-analytics-hub \
    --name api-logs \
    --message-retention 7 \
    --partition-count 4

# Get connection string
CONNECTION_STRING=$(az eventhubs namespace authorization-rule keys list \
    --resource-group myResourceGroup \
    --namespace-name apim-analytics-hub \
    --name RootManageSharedAccessKey \
    --query primaryConnectionString -o tsv)

# Create logger in APIM
az apim logger create \
    --resource-group myResourceGroup \
    --service-name myAPIM \
    --logger-id analytics-logger \
    --logger-type azureEventHub \
    --description "Logger for API analytics" \
    --credentials "{\"name\":\"api-logs\",\"connectionString\":\"$CONNECTION_STRING\"}"
```

**Comprehensive Logging Policy:**

```xml
<policies>
    <inbound>
        <base />

        <!-- Capture request details -->
        <set-variable name="requestBody" value="@(context.Request.Body?.As<string>(preserveContent: true) ?? "")" />
        <set-variable name="requestStartTime" value="@(DateTime.UtcNow)" />

        <!-- Log request to Event Hub -->
        <log-to-eventhub logger-id="analytics-logger" partition-id="0">@{
            var requestHeaders = new JObject();
            foreach (var header in context.Request.Headers)
            {
                if (!header.Key.Equals("Authorization", StringComparison.OrdinalIgnoreCase) &&
                    !header.Key.Equals("Ocp-Apim-Subscription-Key", StringComparison.OrdinalIgnoreCase))
                {
                    requestHeaders.Add(header.Key, string.Join(",", header.Value));
                }
            }

            return new JObject(
                new JProperty("eventType", "Request"),
                new JProperty("timestamp", DateTime.UtcNow.ToString("o")),
                new JProperty("requestId", context.RequestId),
                new JProperty("correlationId", context.Request.Headers.GetValueOrDefault("X-Correlation-Id", context.RequestId.ToString())),
                new JProperty("api", new JObject(
                    new JProperty("id", context.Api.Id),
                    new JProperty("name", context.Api.Name),
                    new JProperty("version", context.Api.Version),
                    new JProperty("revision", context.Api.Revision)
                )),
                new JProperty("operation", new JObject(
                    new JProperty("id", context.Operation.Id),
                    new JProperty("name", context.Operation.Name),
                    new JProperty("method", context.Operation.Method)
                )),
                new JProperty("request", new JObject(
                    new JProperty("method", context.Request.Method),
                    new JProperty("url", context.Request.Url.ToString()),
                    new JProperty("path", context.Request.Url.Path),
                    new JProperty("queryString", context.Request.Url.QueryString),
                    new JProperty("headers", requestHeaders),
                    new JProperty("bodySize", ((string)context.Variables["requestBody"]).Length)
                )),
                new JProperty("client", new JObject(
                    new JProperty("ip", context.Request.IpAddress),
                    new JProperty("userAgent", context.Request.Headers.GetValueOrDefault("User-Agent", ""))
                )),
                new JProperty("subscription", new JObject(
                    new JProperty("id", context.Subscription?.Id),
                    new JProperty("name", context.Subscription?.Name)
                )),
                new JProperty("product", new JObject(
                    new JProperty("id", context.Product?.Id),
                    new JProperty("name", context.Product?.Name)
                ))
            ).ToString();
        }</log-to-eventhub>
    </inbound>
    <backend>
        <base />
    </backend>
    <outbound>
        <base />

        <!-- Log response to Event Hub -->
        <log-to-eventhub logger-id="analytics-logger" partition-id="1">@{
            var startTime = (DateTime)context.Variables["requestStartTime"];
            var duration = (DateTime.UtcNow - startTime).TotalMilliseconds;

            return new JObject(
                new JProperty("eventType", "Response"),
                new JProperty("timestamp", DateTime.UtcNow.ToString("o")),
                new JProperty("requestId", context.RequestId),
                new JProperty("response", new JObject(
                    new JProperty("statusCode", context.Response.StatusCode),
                    new JProperty("statusReason", context.Response.StatusReason),
                    new JProperty("bodySize", context.Response.Body?.As<string>()?.Length ?? 0)
                )),
                new JProperty("performance", new JObject(
                    new JProperty("totalDuration", duration),
                    new JProperty("backendDuration", context.Elapsed.TotalMilliseconds),
                    new JProperty("clientDuration", duration - context.Elapsed.TotalMilliseconds)
                )),
                new JProperty("cache", new JObject(
                    new JProperty("hit", context.Response.Headers.ContainsKey("X-Cache") &&
                                        context.Response.Headers["X-Cache"].Contains("HIT"))
                ))
            ).ToString();
        }</log-to-eventhub>
    </outbound>
    <on-error>
        <base />

        <!-- Log errors to Event Hub -->
        <log-to-eventhub logger-id="analytics-logger" partition-id="2">@{
            return new JObject(
                new JProperty("eventType", "Error"),
                new JProperty("timestamp", DateTime.UtcNow.ToString("o")),
                new JProperty("requestId", context.RequestId),
                new JProperty("error", new JObject(
                    new JProperty("source", context.LastError.Source),
                    new JProperty("reason", context.LastError.Reason),
                    new JProperty("message", context.LastError.Message),
                    new JProperty("scope", context.LastError.Scope),
                    new JProperty("section", context.LastError.Section)
                ))
            ).ToString();
        }</log-to-eventhub>
    </on-error>
</policies>
```

### Stream Analytics Query

**Create Stream Analytics Job:**

```sql
-- Input: Event Hub (api-logs)
-- Output: Data Lake Storage

-- Query for real-time API metrics
SELECT
    System.Timestamp() AS WindowEnd,
    api.id AS ApiId,
    api.name AS ApiName,
    operation.id AS OperationId,
    COUNT(*) AS RequestCount,
    AVG(performance.totalDuration) AS AvgResponseTime,
    MAX(performance.totalDuration) AS MaxResponseTime,
    MIN(performance.totalDuration) AS MinResponseTime,
    SUM(CASE WHEN response.statusCode >= 200 AND response.statusCode < 300 THEN 1 ELSE 0 END) AS SuccessCount,
    SUM(CASE WHEN response.statusCode >= 400 AND response.statusCode < 500 THEN 1 ELSE 0 END) AS ClientErrorCount,
    SUM(CASE WHEN response.statusCode >= 500 THEN 1 ELSE 0 END) AS ServerErrorCount
INTO
    [datalake-output]
FROM
    [eventhub-input] TIMESTAMP BY timestamp
WHERE
    eventType = 'Response'
GROUP BY
    api.id, api.name, operation.id,
    TumblingWindow(minute, 5)

-- Query for error analysis
SELECT
    System.Timestamp() AS WindowEnd,
    error.source AS ErrorSource,
    error.reason AS ErrorReason,
    error.message AS ErrorMessage,
    COUNT(*) AS ErrorCount
INTO
    [datalake-errors]
FROM
    [eventhub-input] TIMESTAMP BY timestamp
WHERE
    eventType = 'Error'
GROUP BY
    error.source, error.reason, error.message,
    TumblingWindow(minute, 5)

-- Query for vendor usage tracking
SELECT
    System.Timestamp() AS WindowEnd,
    subscription.id AS SubscriptionId,
    subscription.name AS VendorName,
    product.id AS ProductId,
    COUNT(*) AS RequestCount,
    SUM(request.bodySize) AS TotalRequestSize,
    SUM(response.bodySize) AS TotalResponseSize,
    AVG(performance.totalDuration) AS AvgResponseTime
INTO
    [datalake-vendor-usage]
FROM
    [eventhub-input] TIMESTAMP BY timestamp
WHERE
    eventType = 'Response'
GROUP BY
    subscription.id, subscription.name, product.id,
    TumblingWindow(hour, 1)
```

### Data Lake Storage Configuration

**ARM Template for Data Lake Setup:**

```json
{
    "$schema": "https://schema.management.azure.com/schemas/2019-04-01/deploymentTemplate.json#",
    "contentVersion": "1.0.0.0",
    "parameters": {
        "storageAccountName": {
            "type": "string",
            "metadata": {
                "description": "Name of the Data Lake Storage account"
            }
        },
        "location": {
            "type": "string",
            "defaultValue": "[resourceGroup().location]"
        }
    },
    "resources": [
        {
            "type": "Microsoft.Storage/storageAccounts",
            "apiVersion": "2021-08-01",
            "name": "[parameters('storageAccountName')]",
            "location": "[parameters('location')]",
            "sku": {
                "name": "Standard_LRS"
            },
            "kind": "StorageV2",
            "properties": {
                "isHnsEnabled": true,
                "accessTier": "Hot",
                "supportsHttpsTrafficOnly": true,
                "minimumTlsVersion": "TLS1_2"
            }
        },
        {
            "type": "Microsoft.Storage/storageAccounts/blobServices/containers",
            "apiVersion": "2021-08-01",
            "name": "[concat(parameters('storageAccountName'), '/default/api-analytics')]",
            "dependsOn": [
                "[resourceId('Microsoft.Storage/storageAccounts', parameters('storageAccountName'))]"
            ],
            "properties": {
                "publicAccess": "None"
            }
        },
        {
            "type": "Microsoft.Storage/storageAccounts/blobServices/containers",
            "apiVersion": "2021-08-01",
            "name": "[concat(parameters('storageAccountName'), '/default/api-errors')]",
            "dependsOn": [
                "[resourceId('Microsoft.Storage/storageAccounts', parameters('storageAccountName'))]"
            ],
            "properties": {
                "publicAccess": "None"
            }
        },
        {
            "type": "Microsoft.Storage/storageAccounts/blobServices/containers",
            "apiVersion": "2021-08-01",
            "name": "[concat(parameters('storageAccountName'), '/default/vendor-usage')]",
            "dependsOn": [
                "[resourceId('Microsoft.Storage/storageAccounts', parameters('storageAccountName'))]"
            ],
            "properties": {
                "publicAccess": "None"
            }
        }
    ]
}
```

### Synapse Analytics Integration

**Create External Tables:**

```sql
-- Create external data source
CREATE EXTERNAL DATA SOURCE ApiAnalyticsDataLake
WITH (
    LOCATION = 'abfss://api-analytics@yourdatalake.dfs.core.windows.net',
    CREDENTIAL = DataLakeCredential
);

-- Create file format
CREATE EXTERNAL FILE FORMAT ParquetFormat
WITH (
    FORMAT_TYPE = PARQUET,
    DATA_COMPRESSION = 'org.apache.hadoop.io.compress.SnappyCodec'
);

-- Create external table for API metrics
CREATE EXTERNAL TABLE dbo.ApiMetrics
(
    WindowEnd DATETIME2,
    ApiId NVARCHAR(100),
    ApiName NVARCHAR(200),
    OperationId NVARCHAR(100),
    RequestCount INT,
    AvgResponseTime FLOAT,
    MaxResponseTime FLOAT,
    MinResponseTime FLOAT,
    SuccessCount INT,
    ClientErrorCount INT,
    ServerErrorCount INT
)
WITH (
    LOCATION = '/metrics/',
    DATA_SOURCE = ApiAnalyticsDataLake,
    FILE_FORMAT = ParquetFormat
);

-- Create external table for vendor usage
CREATE EXTERNAL TABLE dbo.VendorUsage
(
    WindowEnd DATETIME2,
    SubscriptionId NVARCHAR(100),
    VendorName NVARCHAR(200),
    ProductId NVARCHAR(100),
    RequestCount INT,
    TotalRequestSize BIGINT,
    TotalResponseSize BIGINT,
    AvgResponseTime FLOAT
)
WITH (
    LOCATION = '/vendor-usage/',
    DATA_SOURCE = ApiAnalyticsDataLake,
    FILE_FORMAT = ParquetFormat
);

-- Analytics queries

-- API performance summary
SELECT
    ApiName,
    OperationId,
    SUM(RequestCount) AS TotalRequests,
    AVG(AvgResponseTime) AS OverallAvgResponseTime,
    SUM(SuccessCount) * 100.0 / SUM(RequestCount) AS SuccessRate,
    SUM(ServerErrorCount) * 100.0 / SUM(RequestCount) AS ErrorRate
FROM dbo.ApiMetrics
WHERE WindowEnd >= DATEADD(day, -7, GETUTCDATE())
GROUP BY ApiName, OperationId
ORDER BY TotalRequests DESC;

-- Vendor usage report
SELECT
    VendorName,
    ProductId,
    SUM(RequestCount) AS TotalRequests,
    SUM(TotalRequestSize) / 1024.0 / 1024.0 AS TotalRequestSizeMB,
    SUM(TotalResponseSize) / 1024.0 / 1024.0 AS TotalResponseSizeMB,
    AVG(AvgResponseTime) AS AvgResponseTime
FROM dbo.VendorUsage
WHERE WindowEnd >= DATEADD(month, -1, GETUTCDATE())
GROUP BY VendorName, ProductId
ORDER BY TotalRequests DESC;

-- Hourly usage patterns
SELECT
    DATEPART(hour, WindowEnd) AS HourOfDay,
    SUM(RequestCount) AS TotalRequests,
    AVG(AvgResponseTime) AS AvgResponseTime
FROM dbo.ApiMetrics
WHERE WindowEnd >= DATEADD(day, -30, GETUTCDATE())
GROUP BY DATEPART(hour, WindowEnd)
ORDER BY HourOfDay;
```

### Power BI Dashboard Queries

**DAX Measures for API Analytics:**

```dax
// Total API Calls
Total API Calls = SUM(ApiMetrics[RequestCount])

// Success Rate
Success Rate =
DIVIDE(
    SUM(ApiMetrics[SuccessCount]),
    SUM(ApiMetrics[RequestCount]),
    0
) * 100

// Average Response Time
Avg Response Time =
AVERAGE(ApiMetrics[AvgResponseTime])

// Error Rate
Error Rate =
DIVIDE(
    SUM(ApiMetrics[ClientErrorCount]) + SUM(ApiMetrics[ServerErrorCount]),
    SUM(ApiMetrics[RequestCount]),
    0
) * 100

// P95 Response Time (approximation)
P95 Response Time =
PERCENTILE.INC(ApiMetrics[MaxResponseTime], 0.95)

// Week over Week Growth
WoW Growth =
VAR CurrentWeek = [Total API Calls]
VAR PreviousWeek =
    CALCULATE(
        [Total API Calls],
        DATEADD(ApiMetrics[WindowEnd], -7, DAY)
    )
RETURN
DIVIDE(CurrentWeek - PreviousWeek, PreviousWeek, 0) * 100

// Top APIs by Usage
Top APIs =
TOPN(
    10,
    SUMMARIZE(
        ApiMetrics,
        ApiMetrics[ApiName],
        "Total Calls", [Total API Calls]
    ),
    [Total Calls],
    DESC
)

// Vendor Usage Trend
Vendor Usage Trend =
SUMMARIZE(
    VendorUsage,
    VendorUsage[VendorName],
    VendorUsage[WindowEnd],
    "Daily Calls", SUM(VendorUsage[RequestCount])
)
```

---

## Appendix

### Common Policy Snippets

#### Request ID Propagation

```xml
<set-header name="X-Request-ID" exists-action="skip">
    <value>@(context.RequestId.ToString())</value>
</set-header>
```

#### Backend Authentication

```xml
<authentication-managed-identity resource="https://backend-api.azurewebsites.net" />
```

#### Response Compression

```xml
<set-header name="Accept-Encoding" exists-action="override">
    <value>gzip, deflate</value>
</set-header>
```

### Troubleshooting

#### Enable Tracing

```xml
<trace source="custom-trace" severity="information">
    <message>@($"Processing request for {context.Request.Url.Path}")</message>
    <metadata name="subscriptionId" value="@(context.Subscription?.Id ?? "anonymous")" />
</trace>
```

#### Debug Mode Policy

```xml
<choose>
    <when condition="@(context.Request.Headers.GetValueOrDefault("X-Debug", "false") == "true")">
        <return-response>
            <set-status code="200" />
            <set-body>@{
                return new JObject(
                    new JProperty("requestId", context.RequestId),
                    new JProperty("timestamp", DateTime.UtcNow),
                    new JProperty("subscription", context.Subscription?.Id),
                    new JProperty("product", context.Product?.Id),
                    new JProperty("api", context.Api.Id),
                    new JProperty("operation", context.Operation.Id),
                    new JProperty("headers", JObject.FromObject(
                        context.Request.Headers.ToDictionary(h => h.Key, h => string.Join(",", h.Value))
                    ))
                ).ToString();
            }</set-body>
        </return-response>
    </when>
</choose>
```

### Best Practices

1. **Security**
   - Always validate JWT tokens on sensitive endpoints
   - Use managed identities for backend authentication
   - Implement rate limiting to prevent abuse
   - Enable mTLS for high-security scenarios

2. **Performance**
   - Cache responses when possible
   - Use connection pooling for backends
   - Implement circuit breakers for unreliable services
   - Minimize policy complexity

3. **Monitoring**
   - Log all requests to Event Hub for analytics
   - Set up alerts for error rate thresholds
   - Monitor backend health
   - Track API version usage

4. **Vendor Management**
   - Use products to group APIs for vendors
   - Implement tiered access with quotas
   - Monitor vendor usage patterns
   - Automate onboarding with templates

---

## References

- [Azure API Management Documentation](https://docs.microsoft.com/azure/api-management/)
- [API Management Policies Reference](https://docs.microsoft.com/azure/api-management/api-management-policies)
- [OpenAPI Specification](https://swagger.io/specification/)
- [Azure Event Hubs](https://docs.microsoft.com/azure/event-hubs/)
- [Azure Synapse Analytics](https://docs.microsoft.com/azure/synapse-analytics/)
