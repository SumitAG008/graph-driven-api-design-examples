# Azure API Management - Comprehensive Documentation

This guide provides comprehensive documentation for Azure API Management (APIM), covering API complexity levels, implementation patterns, testing strategies, and enterprise integration scenarios.

---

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

Azure API Management (APIM) is a fully managed service that enables organizations to publish, secure, transform, maintain, and monitor APIs. It acts as a facade for backend services, providing consistent configuration of security, rate limiting, monitoring, and more.

### Key Components

- **API Gateway**: Entry point for all API calls, enforces policies
- **Developer Portal**: Auto-generated website for API documentation
- **Management Plane**: Azure portal interface for configuration
- **Publisher Portal**: Administrative interface for API publishers

### Architecture Patterns

```
┌─────────────────┐     ┌──────────────┐     ┌─────────────────┐
│   Consumers     │────▶│  API Gateway │────▶│ Backend Services│
│ (Apps/Vendors)  │     │   (APIM)     │     │                 │
└─────────────────┘     └──────────────┘     └─────────────────┘
                              │
                              ▼
                    ┌──────────────────┐
                    │ Analytics & Logs │
                    │  (Data Lake)     │
                    └──────────────────┘
```

---

## API Complexity Levels

### Low Complexity APIs

Low complexity APIs are simple, stateless endpoints that typically perform straightforward CRUD operations or return static/cached data.

#### Characteristics
- Single backend service
- Simple request/response transformation
- Basic authentication
- Minimal business logic
- Response caching suitable

#### Example 1: Health Check Endpoint

**OpenAPI Specification:**

```yaml
openapi: 3.0.1
info:
  title: Health Check API
  description: Simple health check endpoint for monitoring
  version: 1.0.0
paths:
  /health:
    get:
      operationId: getHealth
      summary: Get service health status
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
                    example: "healthy"
                  timestamp:
                    type: string
                    format: date-time
                  version:
                    type: string
                    example: "1.0.0"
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
            <value>@(context.Response.Headers.GetValueOrDefault("X-Cache", "MISS"))</value>
        </set-header>
    </outbound>
    <on-error>
        <base />
    </on-error>
</policies>
```

#### Example 2: Configuration Endpoint

**OpenAPI Specification:**

```yaml
openapi: 3.0.1
info:
  title: Configuration API
  description: Returns application configuration settings
  version: 1.0.0
paths:
  /config:
    get:
      operationId: getConfiguration
      summary: Get application configuration
      parameters:
        - name: environment
          in: query
          schema:
            type: string
            enum: [dev, staging, prod]
          required: true
      responses:
        '200':
          description: Configuration retrieved successfully
          content:
            application/json:
              schema:
                type: object
                properties:
                  environment:
                    type: string
                  features:
                    type: object
                    additionalProperties:
                      type: boolean
                  settings:
                    type: object
```

**APIM Policy with Named Values:**

```xml
<policies>
    <inbound>
        <base />
        <set-variable name="environment" value="@(context.Request.Url.Query.GetValueOrDefault("environment", "prod"))" />
        <choose>
            <when condition="@(context.Variables.GetValueOrDefault<string>("environment") == "prod")">
                <set-backend-service base-url="{{prod-config-backend}}" />
            </when>
            <when condition="@(context.Variables.GetValueOrDefault<string>("environment") == "staging")">
                <set-backend-service base-url="{{staging-config-backend}}" />
            </when>
            <otherwise>
                <set-backend-service base-url="{{dev-config-backend}}" />
            </otherwise>
        </choose>
        <cache-lookup vary-by-developer="false" vary-by-developer-groups="false">
            <vary-by-query-parameter>environment</vary-by-query-parameter>
        </cache-lookup>
    </inbound>
    <backend>
        <base />
    </backend>
    <outbound>
        <base />
        <cache-store duration="300" />
    </outbound>
    <on-error>
        <base />
        <return-response>
            <set-status code="500" reason="Internal Server Error" />
            <set-body>@{
                return new JObject(
                    new JProperty("error", "Configuration service unavailable"),
                    new JProperty("timestamp", DateTime.UtcNow.ToString("o"))
                ).ToString();
            }</set-body>
        </return-response>
    </on-error>
</policies>
```

#### Example 3: Simple Data Retrieval

**OpenAPI Specification:**

```yaml
openapi: 3.0.1
info:
  title: Product Catalog API
  description: Simple product listing endpoint
  version: 1.0.0
paths:
  /products:
    get:
      operationId: listProducts
      summary: List all products
      parameters:
        - name: category
          in: query
          schema:
            type: string
        - name: limit
          in: query
          schema:
            type: integer
            default: 20
            maximum: 100
      responses:
        '200':
          description: Products retrieved successfully
          content:
            application/json:
              schema:
                type: object
                properties:
                  products:
                    type: array
                    items:
                      $ref: '#/components/schemas/Product'
                  total:
                    type: integer

components:
  schemas:
    Product:
      type: object
      properties:
        id:
          type: string
        name:
          type: string
        category:
          type: string
        price:
          type: number
          format: double
```

**APIM Policy:**

```xml
<policies>
    <inbound>
        <base />
        <set-variable name="limit" value="@{
            var limit = context.Request.Url.Query.GetValueOrDefault("limit", "20");
            int parsedLimit;
            if (int.TryParse(limit, out parsedLimit)) {
                return Math.Min(parsedLimit, 100).ToString();
            }
            return "20";
        }" />
        <set-query-parameter name="limit" exists-action="override">
            <value>@(context.Variables.GetValueOrDefault<string>("limit"))</value>
        </set-query-parameter>
    </inbound>
    <backend>
        <base />
    </backend>
    <outbound>
        <base />
        <set-header name="X-Total-Count" exists-action="override">
            <value>@(context.Response.Headers.GetValueOrDefault("X-Total-Count", "0"))</value>
        </set-header>
    </outbound>
    <on-error>
        <base />
    </on-error>
</policies>
```

---

### Medium Complexity APIs

Medium complexity APIs involve multiple backend calls, data transformation, conditional logic, and more sophisticated security requirements.

#### Characteristics
- Multiple backend service orchestration
- Complex request/response transformations
- Conditional routing based on request data
- Integration with external authentication providers
- Data aggregation from multiple sources

#### Example 1: Order Aggregation API

**OpenAPI Specification:**

```yaml
openapi: 3.0.1
info:
  title: Order Aggregation API
  description: Aggregates order data from multiple backend services
  version: 1.0.0
paths:
  /orders/{orderId}/details:
    get:
      operationId: getOrderDetails
      summary: Get complete order details with customer and product information
      parameters:
        - name: orderId
          in: path
          required: true
          schema:
            type: string
      responses:
        '200':
          description: Complete order details
          content:
            application/json:
              schema:
                $ref: '#/components/schemas/OrderDetails'
        '404':
          description: Order not found

components:
  schemas:
    OrderDetails:
      type: object
      properties:
        order:
          $ref: '#/components/schemas/Order'
        customer:
          $ref: '#/components/schemas/Customer'
        products:
          type: array
          items:
            $ref: '#/components/schemas/Product'
        shipping:
          $ref: '#/components/schemas/ShippingInfo'
    Order:
      type: object
      properties:
        id:
          type: string
        status:
          type: string
        createdAt:
          type: string
          format: date-time
        totalAmount:
          type: number
    Customer:
      type: object
      properties:
        id:
          type: string
        name:
          type: string
        email:
          type: string
    Product:
      type: object
      properties:
        id:
          type: string
        name:
          type: string
        quantity:
          type: integer
        unitPrice:
          type: number
    ShippingInfo:
      type: object
      properties:
        carrier:
          type: string
        trackingNumber:
          type: string
        estimatedDelivery:
          type: string
          format: date
```

**APIM Policy with Service Orchestration:**

```xml
<policies>
    <inbound>
        <base />
        <set-variable name="orderId" value="@(context.Request.MatchedParameters["orderId"])" />
    </inbound>
    <backend>
        <!-- Call Order Service -->
        <send-request mode="new" response-variable-name="orderResponse" timeout="20" ignore-error="false">
            <set-url>@($"{{order-service-url}}/orders/{context.Variables["orderId"]}")</set-url>
            <set-method>GET</set-method>
            <set-header name="Authorization" exists-action="override">
                <value>@(context.Request.Headers.GetValueOrDefault("Authorization", ""))</value>
            </set-header>
        </send-request>

        <!-- Extract customer ID and product IDs from order -->
        <set-variable name="orderData" value="@(((IResponse)context.Variables["orderResponse"]).Body.As<JObject>())" />
        <set-variable name="customerId" value="@(((JObject)context.Variables["orderData"])["customerId"].ToString())" />
        <set-variable name="productIds" value="@{
            var order = (JObject)context.Variables["orderData"];
            var items = (JArray)order["items"];
            return string.Join(",", items.Select(i => i["productId"].ToString()));
        }" />

        <!-- Parallel calls for customer, products, and shipping -->
        <send-request mode="new" response-variable-name="customerResponse" timeout="20" ignore-error="true">
            <set-url>@($"{{customer-service-url}}/customers/{context.Variables["customerId"]}")</set-url>
            <set-method>GET</set-method>
            <set-header name="Authorization" exists-action="override">
                <value>@(context.Request.Headers.GetValueOrDefault("Authorization", ""))</value>
            </set-header>
        </send-request>

        <send-request mode="new" response-variable-name="productsResponse" timeout="20" ignore-error="true">
            <set-url>@($"{{product-service-url}}/products?ids={context.Variables["productIds"]}")</set-url>
            <set-method>GET</set-method>
        </send-request>

        <send-request mode="new" response-variable-name="shippingResponse" timeout="20" ignore-error="true">
            <set-url>@($"{{shipping-service-url}}/shipments/order/{context.Variables["orderId"]}")</set-url>
            <set-method>GET</set-method>
        </send-request>
    </backend>
    <outbound>
        <base />
        <return-response>
            <set-status code="200" reason="OK" />
            <set-header name="Content-Type" exists-action="override">
                <value>application/json</value>
            </set-header>
            <set-body>@{
                var order = (JObject)context.Variables["orderData"];

                JObject customer = null;
                var customerResp = (IResponse)context.Variables["customerResponse"];
                if (customerResp.StatusCode == 200) {
                    customer = customerResp.Body.As<JObject>();
                }

                JArray products = null;
                var productsResp = (IResponse)context.Variables["productsResponse"];
                if (productsResp.StatusCode == 200) {
                    products = productsResp.Body.As<JArray>();
                }

                JObject shipping = null;
                var shippingResp = (IResponse)context.Variables["shippingResponse"];
                if (shippingResp.StatusCode == 200) {
                    shipping = shippingResp.Body.As<JObject>();
                }

                return new JObject(
                    new JProperty("order", order),
                    new JProperty("customer", customer ?? new JObject()),
                    new JProperty("products", products ?? new JArray()),
                    new JProperty("shipping", shipping ?? new JObject())
                ).ToString();
            }</set-body>
        </return-response>
    </outbound>
    <on-error>
        <base />
        <choose>
            <when condition="@(context.LastError.Source == "order-service")">
                <return-response>
                    <set-status code="404" reason="Not Found" />
                    <set-body>@{
                        return new JObject(
                            new JProperty("error", "Order not found"),
                            new JProperty("orderId", context.Variables["orderId"])
                        ).ToString();
                    }</set-body>
                </return-response>
            </when>
            <otherwise>
                <return-response>
                    <set-status code="500" reason="Internal Server Error" />
                    <set-body>@{
                        return new JObject(
                            new JProperty("error", "Service temporarily unavailable"),
                            new JProperty("message", context.LastError.Message)
                        ).ToString();
                    }</set-body>
                </return-response>
            </otherwise>
        </choose>
    </on-error>
</policies>
```

#### Example 2: SOAP to REST Transformation

**OpenAPI Specification:**

```yaml
openapi: 3.0.1
info:
  title: Legacy Integration API
  description: REST facade for legacy SOAP services
  version: 1.0.0
paths:
  /customers/{customerId}/creditScore:
    get:
      operationId: getCreditScore
      summary: Get customer credit score from legacy system
      parameters:
        - name: customerId
          in: path
          required: true
          schema:
            type: string
      responses:
        '200':
          description: Credit score retrieved
          content:
            application/json:
              schema:
                type: object
                properties:
                  customerId:
                    type: string
                  score:
                    type: integer
                  rating:
                    type: string
                    enum: [Excellent, Good, Fair, Poor]
                  lastUpdated:
                    type: string
                    format: date-time
```

**APIM Policy for SOAP to REST:**

```xml
<policies>
    <inbound>
        <base />
        <set-variable name="customerId" value="@(context.Request.MatchedParameters["customerId"])" />
        <set-header name="Content-Type" exists-action="override">
            <value>text/xml</value>
        </set-header>
        <set-header name="SOAPAction" exists-action="override">
            <value>GetCreditScore</value>
        </set-header>
        <set-body>@{
            return $@"<?xml version=""1.0"" encoding=""utf-8""?>
                <soap:Envelope xmlns:soap=""http://schemas.xmlsoap.org/soap/envelope/""
                               xmlns:cs=""http://legacy.example.com/creditservice"">
                    <soap:Header>
                        <cs:AuthToken>{context.Request.Headers.GetValueOrDefault("Authorization", "").Replace("Bearer ", "")}</cs:AuthToken>
                    </soap:Header>
                    <soap:Body>
                        <cs:GetCreditScoreRequest>
                            <cs:CustomerId>{context.Variables["customerId"]}</cs:CustomerId>
                        </cs:GetCreditScoreRequest>
                    </soap:Body>
                </soap:Envelope>";
        }</set-body>
        <set-backend-service base-url="{{legacy-soap-endpoint}}" />
    </inbound>
    <backend>
        <base />
    </backend>
    <outbound>
        <base />
        <set-header name="Content-Type" exists-action="override">
            <value>application/json</value>
        </set-header>
        <set-body>@{
            var soapResponse = context.Response.Body.As<XElement>();
            XNamespace ns = "http://legacy.example.com/creditservice";

            var result = soapResponse.Descendants(ns + "GetCreditScoreResponse").FirstOrDefault();

            if (result == null) {
                return new JObject(
                    new JProperty("error", "Invalid response from legacy system")
                ).ToString();
            }

            var score = int.Parse(result.Element(ns + "Score")?.Value ?? "0");
            string rating;
            if (score >= 750) rating = "Excellent";
            else if (score >= 700) rating = "Good";
            else if (score >= 650) rating = "Fair";
            else rating = "Poor";

            return new JObject(
                new JProperty("customerId", context.Variables["customerId"]),
                new JProperty("score", score),
                new JProperty("rating", rating),
                new JProperty("lastUpdated", DateTime.Parse(result.Element(ns + "LastUpdated")?.Value ?? DateTime.UtcNow.ToString()).ToString("o"))
            ).ToString();
        }</set-body>
    </outbound>
    <on-error>
        <base />
        <return-response>
            <set-status code="502" reason="Bad Gateway" />
            <set-header name="Content-Type" exists-action="override">
                <value>application/json</value>
            </set-header>
            <set-body>@{
                return new JObject(
                    new JProperty("error", "Legacy system unavailable"),
                    new JProperty("message", context.LastError.Message)
                ).ToString();
            }</set-body>
        </return-response>
    </on-error>
</policies>
```

#### Example 3: Conditional Routing with Content Transformation

**OpenAPI Specification:**

```yaml
openapi: 3.0.1
info:
  title: Payment Processing API
  description: Routes payments to appropriate processors
  version: 1.0.0
paths:
  /payments:
    post:
      operationId: processPayment
      summary: Process a payment transaction
      requestBody:
        required: true
        content:
          application/json:
            schema:
              $ref: '#/components/schemas/PaymentRequest'
      responses:
        '200':
          description: Payment processed successfully
          content:
            application/json:
              schema:
                $ref: '#/components/schemas/PaymentResponse'

components:
  schemas:
    PaymentRequest:
      type: object
      required:
        - amount
        - currency
        - paymentMethod
      properties:
        amount:
          type: number
          format: double
        currency:
          type: string
          enum: [USD, EUR, GBP]
        paymentMethod:
          type: string
          enum: [credit_card, bank_transfer, digital_wallet]
        cardDetails:
          $ref: '#/components/schemas/CardDetails'
        bankDetails:
          $ref: '#/components/schemas/BankDetails'
    CardDetails:
      type: object
      properties:
        number:
          type: string
        expiry:
          type: string
        cvv:
          type: string
    BankDetails:
      type: object
      properties:
        accountNumber:
          type: string
        routingNumber:
          type: string
    PaymentResponse:
      type: object
      properties:
        transactionId:
          type: string
        status:
          type: string
          enum: [approved, declined, pending]
        processor:
          type: string
```

**APIM Policy:**

```xml
<policies>
    <inbound>
        <base />
        <set-variable name="paymentRequest" value="@(context.Request.Body.As<JObject>(preserveContent: true))" />
        <set-variable name="paymentMethod" value="@(((JObject)context.Variables["paymentRequest"])["paymentMethod"].ToString())" />
        <set-variable name="amount" value="@(((JObject)context.Variables["paymentRequest"])["amount"].Value<double>())" />

        <!-- Route based on payment method and amount -->
        <choose>
            <when condition="@(context.Variables.GetValueOrDefault<string>("paymentMethod") == "credit_card")">
                <choose>
                    <when condition="@(context.Variables.GetValueOrDefault<double>("amount") > 10000)">
                        <!-- High-value transactions go to premium processor -->
                        <set-backend-service base-url="{{premium-card-processor}}" />
                        <set-variable name="processor" value="premium" />
                    </when>
                    <otherwise>
                        <set-backend-service base-url="{{standard-card-processor}}" />
                        <set-variable name="processor" value="standard" />
                    </otherwise>
                </choose>
                <!-- Transform to card processor format -->
                <set-body>@{
                    var request = (JObject)context.Variables["paymentRequest"];
                    var card = request["cardDetails"];
                    return new JObject(
                        new JProperty("transaction_amount", request["amount"]),
                        new JProperty("currency_code", request["currency"]),
                        new JProperty("card", new JObject(
                            new JProperty("pan", card["number"]),
                            new JProperty("exp", card["expiry"]),
                            new JProperty("security_code", card["cvv"])
                        ))
                    ).ToString();
                }</set-body>
            </when>
            <when condition="@(context.Variables.GetValueOrDefault<string>("paymentMethod") == "bank_transfer")">
                <set-backend-service base-url="{{bank-transfer-processor}}" />
                <set-variable name="processor" value="bank" />
                <!-- Transform to bank transfer format -->
                <set-body>@{
                    var request = (JObject)context.Variables["paymentRequest"];
                    var bank = request["bankDetails"];
                    return new JObject(
                        new JProperty("transfer_amount", request["amount"]),
                        new JProperty("currency", request["currency"]),
                        new JProperty("destination_account", bank["accountNumber"]),
                        new JProperty("routing", bank["routingNumber"])
                    ).ToString();
                }</set-body>
            </when>
            <when condition="@(context.Variables.GetValueOrDefault<string>("paymentMethod") == "digital_wallet")">
                <set-backend-service base-url="{{digital-wallet-processor}}" />
                <set-variable name="processor" value="wallet" />
            </when>
            <otherwise>
                <return-response>
                    <set-status code="400" reason="Bad Request" />
                    <set-body>@{
                        return new JObject(
                            new JProperty("error", "Unsupported payment method"),
                            new JProperty("supportedMethods", new JArray("credit_card", "bank_transfer", "digital_wallet"))
                        ).ToString();
                    }</set-body>
                </return-response>
            </otherwise>
        </choose>
    </inbound>
    <backend>
        <base />
    </backend>
    <outbound>
        <base />
        <!-- Normalize response from different processors -->
        <set-body>@{
            var response = context.Response.Body.As<JObject>();
            var processor = context.Variables.GetValueOrDefault<string>("processor");

            string transactionId, status;

            switch (processor) {
                case "premium":
                case "standard":
                    transactionId = response["txn_id"]?.ToString() ?? response["transaction_id"]?.ToString();
                    status = response["result"]?.ToString()?.ToLower();
                    break;
                case "bank":
                    transactionId = response["reference"]?.ToString();
                    status = response["transfer_status"]?.ToString()?.ToLower();
                    break;
                case "wallet":
                    transactionId = response["id"]?.ToString();
                    status = response["state"]?.ToString()?.ToLower();
                    break;
                default:
                    transactionId = "unknown";
                    status = "error";
                    break;
            }

            return new JObject(
                new JProperty("transactionId", transactionId),
                new JProperty("status", status),
                new JProperty("processor", processor)
            ).ToString();
        }</set-body>
    </outbound>
    <on-error>
        <base />
    </on-error>
</policies>
```

---

### High Complexity APIs

High complexity APIs involve sophisticated patterns like saga orchestration, circuit breakers, event sourcing, and GraphQL federation.

#### Characteristics
- Distributed transaction management
- Event-driven architecture integration
- Circuit breaker and retry patterns
- Complex state management
- Multi-protocol support (REST, GraphQL, gRPC)
- Real-time event streaming

#### Example 1: Saga Pattern for Order Processing

**OpenAPI Specification:**

```yaml
openapi: 3.0.1
info:
  title: Order Processing Saga API
  description: Orchestrates distributed order processing with compensation
  version: 1.0.0
paths:
  /orders:
    post:
      operationId: createOrder
      summary: Create and process a new order with saga orchestration
      requestBody:
        required: true
        content:
          application/json:
            schema:
              $ref: '#/components/schemas/CreateOrderRequest'
      responses:
        '201':
          description: Order created and processing initiated
          content:
            application/json:
              schema:
                $ref: '#/components/schemas/OrderSagaResponse'
        '422':
          description: Order processing failed - compensations executed
          content:
            application/json:
              schema:
                $ref: '#/components/schemas/SagaFailureResponse'

components:
  schemas:
    CreateOrderRequest:
      type: object
      required:
        - customerId
        - items
        - shippingAddress
        - paymentMethod
      properties:
        customerId:
          type: string
        items:
          type: array
          items:
            type: object
            properties:
              productId:
                type: string
              quantity:
                type: integer
        shippingAddress:
          type: object
          properties:
            street:
              type: string
            city:
              type: string
            zipCode:
              type: string
            country:
              type: string
        paymentMethod:
          type: object
          properties:
            type:
              type: string
            token:
              type: string
    OrderSagaResponse:
      type: object
      properties:
        orderId:
          type: string
        sagaId:
          type: string
        status:
          type: string
        steps:
          type: array
          items:
            type: object
            properties:
              name:
                type: string
              status:
                type: string
              timestamp:
                type: string
                format: date-time
    SagaFailureResponse:
      type: object
      properties:
        sagaId:
          type: string
        failedStep:
          type: string
        error:
          type: string
        compensations:
          type: array
          items:
            type: object
            properties:
              step:
                type: string
              status:
                type: string
```

**APIM Policy with Saga Orchestration:**

```xml
<policies>
    <inbound>
        <base />
        <set-variable name="sagaId" value="@(Guid.NewGuid().ToString())" />
        <set-variable name="orderRequest" value="@(context.Request.Body.As<JObject>(preserveContent: true))" />
        <set-variable name="sagaSteps" value="@(new JArray())" />
        <set-variable name="compensations" value="@(new JArray())" />
    </inbound>
    <backend>
        <!-- Step 1: Validate Inventory -->
        <send-request mode="new" response-variable-name="inventoryResponse" timeout="30" ignore-error="false">
            <set-url>{{inventory-service}}/reserve</set-url>
            <set-method>POST</set-method>
            <set-header name="Content-Type" exists-action="override">
                <value>application/json</value>
            </set-header>
            <set-header name="X-Saga-Id" exists-action="override">
                <value>@(context.Variables.GetValueOrDefault<string>("sagaId"))</value>
            </set-header>
            <set-body>@{
                var order = (JObject)context.Variables["orderRequest"];
                return new JObject(
                    new JProperty("sagaId", context.Variables["sagaId"]),
                    new JProperty("items", order["items"])
                ).ToString();
            }</set-body>
        </send-request>

        <choose>
            <when condition="@(((IResponse)context.Variables["inventoryResponse"]).StatusCode != 200)">
                <set-variable name="failedStep" value="inventory_reservation" />
                <set-variable name="errorMessage" value="@(((IResponse)context.Variables["inventoryResponse"]).Body.As<JObject>()["error"]?.ToString() ?? "Inventory reservation failed")" />
            </when>
            <otherwise>
                <!-- Record successful step -->
                <set-variable name="inventoryReservationId" value="@(((IResponse)context.Variables["inventoryResponse"]).Body.As<JObject>()["reservationId"].ToString())" />
                <set-variable name="sagaSteps" value="@{
                    var steps = (JArray)context.Variables["sagaSteps"];
                    steps.Add(new JObject(
                        new JProperty("name", "inventory_reservation"),
                        new JProperty("status", "completed"),
                        new JProperty("reservationId", context.Variables["inventoryReservationId"]),
                        new JProperty("timestamp", DateTime.UtcNow.ToString("o"))
                    ));
                    return steps;
                }" />

                <!-- Step 2: Process Payment -->
                <send-request mode="new" response-variable-name="paymentResponse" timeout="30" ignore-error="false">
                    <set-url>{{payment-service}}/charge</set-url>
                    <set-method>POST</set-method>
                    <set-header name="Content-Type" exists-action="override">
                        <value>application/json</value>
                    </set-header>
                    <set-header name="X-Saga-Id" exists-action="override">
                        <value>@(context.Variables.GetValueOrDefault<string>("sagaId"))</value>
                    </set-header>
                    <set-body>@{
                        var order = (JObject)context.Variables["orderRequest"];
                        var inventoryResp = ((IResponse)context.Variables["inventoryResponse"]).Body.As<JObject>();
                        return new JObject(
                            new JProperty("sagaId", context.Variables["sagaId"]),
                            new JProperty("customerId", order["customerId"]),
                            new JProperty("amount", inventoryResp["totalAmount"]),
                            new JProperty("paymentMethod", order["paymentMethod"])
                        ).ToString();
                    }</set-body>
                </send-request>

                <choose>
                    <when condition="@(((IResponse)context.Variables["paymentResponse"]).StatusCode != 200)">
                        <set-variable name="failedStep" value="payment_processing" />
                        <set-variable name="errorMessage" value="@(((IResponse)context.Variables["paymentResponse"]).Body.As<JObject>()["error"]?.ToString() ?? "Payment processing failed")" />

                        <!-- Compensate: Release inventory -->
                        <send-request mode="new" response-variable-name="inventoryCompensation" timeout="30" ignore-error="true">
                            <set-url>@($"{{{{inventory-service}}}}/reservations/{context.Variables["inventoryReservationId"]}/release")</set-url>
                            <set-method>POST</set-method>
                            <set-header name="X-Saga-Id" exists-action="override">
                                <value>@(context.Variables.GetValueOrDefault<string>("sagaId"))</value>
                            </set-header>
                        </send-request>

                        <set-variable name="compensations" value="@{
                            var comps = (JArray)context.Variables["compensations"];
                            comps.Add(new JObject(
                                new JProperty("step", "inventory_release"),
                                new JProperty("status", ((IResponse)context.Variables["inventoryCompensation"]).StatusCode == 200 ? "completed" : "failed")
                            ));
                            return comps;
                        }" />
                    </when>
                    <otherwise>
                        <set-variable name="paymentTransactionId" value="@(((IResponse)context.Variables["paymentResponse"]).Body.As<JObject>()["transactionId"].ToString())" />
                        <set-variable name="sagaSteps" value="@{
                            var steps = (JArray)context.Variables["sagaSteps"];
                            steps.Add(new JObject(
                                new JProperty("name", "payment_processing"),
                                new JProperty("status", "completed"),
                                new JProperty("transactionId", context.Variables["paymentTransactionId"]),
                                new JProperty("timestamp", DateTime.UtcNow.ToString("o"))
                            ));
                            return steps;
                        }" />

                        <!-- Step 3: Create Shipment -->
                        <send-request mode="new" response-variable-name="shipmentResponse" timeout="30" ignore-error="false">
                            <set-url>{{shipping-service}}/shipments</set-url>
                            <set-method>POST</set-method>
                            <set-header name="Content-Type" exists-action="override">
                                <value>application/json</value>
                            </set-header>
                            <set-header name="X-Saga-Id" exists-action="override">
                                <value>@(context.Variables.GetValueOrDefault<string>("sagaId"))</value>
                            </set-header>
                            <set-body>@{
                                var order = (JObject)context.Variables["orderRequest"];
                                return new JObject(
                                    new JProperty("sagaId", context.Variables["sagaId"]),
                                    new JProperty("items", order["items"]),
                                    new JProperty("shippingAddress", order["shippingAddress"])
                                ).ToString();
                            }</set-body>
                        </send-request>

                        <choose>
                            <when condition="@(((IResponse)context.Variables["shipmentResponse"]).StatusCode != 200)">
                                <set-variable name="failedStep" value="shipment_creation" />
                                <set-variable name="errorMessage" value="@(((IResponse)context.Variables["shipmentResponse"]).Body.As<JObject>()["error"]?.ToString() ?? "Shipment creation failed")" />

                                <!-- Compensate: Refund payment -->
                                <send-request mode="new" response-variable-name="paymentCompensation" timeout="30" ignore-error="true">
                                    <set-url>@($"{{{{payment-service}}}}/transactions/{context.Variables["paymentTransactionId"]}/refund")</set-url>
                                    <set-method>POST</set-method>
                                    <set-header name="X-Saga-Id" exists-action="override">
                                        <value>@(context.Variables.GetValueOrDefault<string>("sagaId"))</value>
                                    </set-header>
                                </send-request>

                                <!-- Compensate: Release inventory -->
                                <send-request mode="new" response-variable-name="inventoryCompensation2" timeout="30" ignore-error="true">
                                    <set-url>@($"{{{{inventory-service}}}}/reservations/{context.Variables["inventoryReservationId"]}/release")</set-url>
                                    <set-method>POST</set-method>
                                    <set-header name="X-Saga-Id" exists-action="override">
                                        <value>@(context.Variables.GetValueOrDefault<string>("sagaId"))</value>
                                    </set-header>
                                </send-request>

                                <set-variable name="compensations" value="@{
                                    var comps = (JArray)context.Variables["compensations"];
                                    comps.Add(new JObject(
                                        new JProperty("step", "payment_refund"),
                                        new JProperty("status", ((IResponse)context.Variables["paymentCompensation"]).StatusCode == 200 ? "completed" : "failed")
                                    ));
                                    comps.Add(new JObject(
                                        new JProperty("step", "inventory_release"),
                                        new JProperty("status", ((IResponse)context.Variables["inventoryCompensation2"]).StatusCode == 200 ? "completed" : "failed")
                                    ));
                                    return comps;
                                }" />
                            </when>
                            <otherwise>
                                <!-- All steps successful -->
                                <set-variable name="shipmentId" value="@(((IResponse)context.Variables["shipmentResponse"]).Body.As<JObject>()["shipmentId"].ToString())" />
                                <set-variable name="sagaSteps" value="@{
                                    var steps = (JArray)context.Variables["sagaSteps"];
                                    steps.Add(new JObject(
                                        new JProperty("name", "shipment_creation"),
                                        new JProperty("status", "completed"),
                                        new JProperty("shipmentId", context.Variables["shipmentId"]),
                                        new JProperty("timestamp", DateTime.UtcNow.ToString("o"))
                                    ));
                                    return steps;
                                }" />

                                <!-- Step 4: Create Order Record -->
                                <send-request mode="new" response-variable-name="orderRecordResponse" timeout="30" ignore-error="false">
                                    <set-url>{{order-service}}/orders</set-url>
                                    <set-method>POST</set-method>
                                    <set-header name="Content-Type" exists-action="override">
                                        <value>application/json</value>
                                    </set-header>
                                    <set-header name="X-Saga-Id" exists-action="override">
                                        <value>@(context.Variables.GetValueOrDefault<string>("sagaId"))</value>
                                    </set-header>
                                    <set-body>@{
                                        var order = (JObject)context.Variables["orderRequest"];
                                        return new JObject(
                                            new JProperty("sagaId", context.Variables["sagaId"]),
                                            new JProperty("customerId", order["customerId"]),
                                            new JProperty("items", order["items"]),
                                            new JProperty("inventoryReservationId", context.Variables["inventoryReservationId"]),
                                            new JProperty("paymentTransactionId", context.Variables["paymentTransactionId"]),
                                            new JProperty("shipmentId", context.Variables["shipmentId"])
                                        ).ToString();
                                    }</set-body>
                                </send-request>

                                <set-variable name="orderId" value="@(((IResponse)context.Variables["orderRecordResponse"]).Body.As<JObject>()["orderId"].ToString())" />
                                <set-variable name="sagaSteps" value="@{
                                    var steps = (JArray)context.Variables["sagaSteps"];
                                    steps.Add(new JObject(
                                        new JProperty("name", "order_record_creation"),
                                        new JProperty("status", "completed"),
                                        new JProperty("orderId", context.Variables["orderId"]),
                                        new JProperty("timestamp", DateTime.UtcNow.ToString("o"))
                                    ));
                                    return steps;
                                }" />
                                <set-variable name="sagaSuccess" value="@(true)" />
                            </otherwise>
                        </choose>
                    </otherwise>
                </choose>
            </otherwise>
        </choose>
    </backend>
    <outbound>
        <base />
        <choose>
            <when condition="@(context.Variables.ContainsKey("sagaSuccess") && context.Variables.GetValueOrDefault<bool>("sagaSuccess"))">
                <return-response>
                    <set-status code="201" reason="Created" />
                    <set-header name="Content-Type" exists-action="override">
                        <value>application/json</value>
                    </set-header>
                    <set-body>@{
                        return new JObject(
                            new JProperty("orderId", context.Variables["orderId"]),
                            new JProperty("sagaId", context.Variables["sagaId"]),
                            new JProperty("status", "completed"),
                            new JProperty("steps", context.Variables["sagaSteps"])
                        ).ToString();
                    }</set-body>
                </return-response>
            </when>
            <otherwise>
                <return-response>
                    <set-status code="422" reason="Unprocessable Entity" />
                    <set-header name="Content-Type" exists-action="override">
                        <value>application/json</value>
                    </set-header>
                    <set-body>@{
                        return new JObject(
                            new JProperty("sagaId", context.Variables["sagaId"]),
                            new JProperty("failedStep", context.Variables.GetValueOrDefault<string>("failedStep")),
                            new JProperty("error", context.Variables.GetValueOrDefault<string>("errorMessage")),
                            new JProperty("compensations", context.Variables["compensations"])
                        ).ToString();
                    }</set-body>
                </return-response>
            </otherwise>
        </choose>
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
                    new JProperty("sagaId", context.Variables.GetValueOrDefault<string>("sagaId")),
                    new JProperty("error", "Unexpected error during saga execution"),
                    new JProperty("message", context.LastError.Message)
                ).ToString();
            }</set-body>
        </return-response>
    </on-error>
</policies>
```

#### Example 2: Circuit Breaker Pattern

**APIM Policy with Circuit Breaker:**

```xml
<policies>
    <inbound>
        <base />
        <!-- Check circuit breaker state from cache -->
        <cache-lookup-value key="circuit-breaker-{{api-name}}" variable-name="circuitState" />

        <choose>
            <when condition="@(context.Variables.ContainsKey("circuitState") && context.Variables.GetValueOrDefault<string>("circuitState") == "open")">
                <!-- Check if it's time to try half-open -->
                <cache-lookup-value key="circuit-breaker-{{api-name}}-opened-at" variable-name="openedAt" />
                <choose>
                    <when condition="@{
                        if (!context.Variables.ContainsKey("openedAt")) return false;
                        var openedAt = DateTime.Parse(context.Variables.GetValueOrDefault<string>("openedAt"));
                        return DateTime.UtcNow.Subtract(openedAt).TotalSeconds > 30; // 30 second timeout
                    }">
                        <!-- Try half-open state -->
                        <set-variable name="circuitState" value="half-open" />
                    </when>
                    <otherwise>
                        <!-- Circuit is open, return cached error -->
                        <return-response>
                            <set-status code="503" reason="Service Unavailable" />
                            <set-header name="Retry-After" exists-action="override">
                                <value>30</value>
                            </set-header>
                            <set-body>@{
                                return new JObject(
                                    new JProperty("error", "Service temporarily unavailable"),
                                    new JProperty("circuitState", "open"),
                                    new JProperty("retryAfter", 30)
                                ).ToString();
                            }</set-body>
                        </return-response>
                    </otherwise>
                </choose>
            </when>
        </choose>
    </inbound>
    <backend>
        <retry condition="@(context.Response.StatusCode >= 500)" count="3" interval="1" max-interval="10" delta="2" first-fast-retry="true">
            <forward-request buffer-request-body="true" />
        </retry>
    </backend>
    <outbound>
        <base />
        <choose>
            <when condition="@(context.Response.StatusCode >= 500)">
                <!-- Increment failure counter -->
                <cache-lookup-value key="circuit-breaker-{{api-name}}-failures" variable-name="failureCount" />
                <set-variable name="newFailureCount" value="@{
                    int count = 0;
                    if (context.Variables.ContainsKey("failureCount")) {
                        int.TryParse(context.Variables.GetValueOrDefault<string>("failureCount"), out count);
                    }
                    return (count + 1).ToString();
                }" />
                <cache-store-value key="circuit-breaker-{{api-name}}-failures" value="@(context.Variables.GetValueOrDefault<string>("newFailureCount"))" duration="60" />

                <!-- Check if we need to open the circuit -->
                <choose>
                    <when condition="@(int.Parse(context.Variables.GetValueOrDefault<string>("newFailureCount")) >= 5)">
                        <!-- Open the circuit -->
                        <cache-store-value key="circuit-breaker-{{api-name}}" value="open" duration="300" />
                        <cache-store-value key="circuit-breaker-{{api-name}}-opened-at" value="@(DateTime.UtcNow.ToString("o"))" duration="300" />
                        <!-- Reset failure counter -->
                        <cache-remove-value key="circuit-breaker-{{api-name}}-failures" />
                    </when>
                </choose>
            </when>
            <when condition="@(context.Response.StatusCode < 500)">
                <!-- Success - reset circuit if half-open, clear failures -->
                <choose>
                    <when condition="@(context.Variables.ContainsKey("circuitState") && context.Variables.GetValueOrDefault<string>("circuitState") == "half-open")">
                        <!-- Close the circuit -->
                        <cache-store-value key="circuit-breaker-{{api-name}}" value="closed" duration="300" />
                    </when>
                </choose>
                <!-- Reset failure counter on success -->
                <cache-remove-value key="circuit-breaker-{{api-name}}-failures" />
            </when>
        </choose>
    </outbound>
    <on-error>
        <base />
        <!-- Count errors as failures -->
        <cache-lookup-value key="circuit-breaker-{{api-name}}-failures" variable-name="failureCount" />
        <set-variable name="newFailureCount" value="@{
            int count = 0;
            if (context.Variables.ContainsKey("failureCount")) {
                int.TryParse(context.Variables.GetValueOrDefault<string>("failureCount"), out count);
            }
            return (count + 1).ToString();
        }" />
        <cache-store-value key="circuit-breaker-{{api-name}}-failures" value="@(context.Variables.GetValueOrDefault<string>("newFailureCount"))" duration="60" />

        <choose>
            <when condition="@(int.Parse(context.Variables.GetValueOrDefault<string>("newFailureCount")) >= 5)">
                <cache-store-value key="circuit-breaker-{{api-name}}" value="open" duration="300" />
                <cache-store-value key="circuit-breaker-{{api-name}}-opened-at" value="@(DateTime.UtcNow.ToString("o"))" duration="300" />
                <cache-remove-value key="circuit-breaker-{{api-name}}-failures" />
            </when>
        </choose>
    </on-error>
</policies>
```

#### Example 3: GraphQL Federation Gateway

**OpenAPI Specification for GraphQL Endpoint:**

```yaml
openapi: 3.0.1
info:
  title: GraphQL Federation Gateway
  description: Unified GraphQL gateway federating multiple subgraphs
  version: 1.0.0
paths:
  /graphql:
    post:
      operationId: executeGraphQL
      summary: Execute a GraphQL query across federated services
      requestBody:
        required: true
        content:
          application/json:
            schema:
              type: object
              required:
                - query
              properties:
                query:
                  type: string
                variables:
                  type: object
                operationName:
                  type: string
      responses:
        '200':
          description: GraphQL response
          content:
            application/json:
              schema:
                type: object
                properties:
                  data:
                    type: object
                  errors:
                    type: array
                    items:
                      type: object
```

**APIM Policy for GraphQL Gateway:**

```xml
<policies>
    <inbound>
        <base />
        <set-variable name="graphqlRequest" value="@(context.Request.Body.As<JObject>(preserveContent: true))" />
        <set-variable name="query" value="@(((JObject)context.Variables["graphqlRequest"])["query"].ToString())" />

        <!-- Introspection query handling -->
        <choose>
            <when condition="@(context.Variables.GetValueOrDefault<string>("query").Contains("__schema") || context.Variables.GetValueOrDefault<string>("query").Contains("__type"))">
                <!-- Route to schema service -->
                <set-backend-service base-url="{{graphql-schema-service}}" />
            </when>
            <otherwise>
                <!-- Parse query to determine which subgraphs are needed -->
                <set-variable name="requiredSubgraphs" value="@{
                    var query = context.Variables.GetValueOrDefault<string>("query");
                    var subgraphs = new List<string>();

                    if (query.Contains("user") || query.Contains("User")) subgraphs.Add("users");
                    if (query.Contains("product") || query.Contains("Product")) subgraphs.Add("products");
                    if (query.Contains("order") || query.Contains("Order")) subgraphs.Add("orders");
                    if (query.Contains("review") || query.Contains("Review")) subgraphs.Add("reviews");

                    return string.Join(",", subgraphs);
                }" />
            </otherwise>
        </choose>

        <!-- Validate query complexity -->
        <set-variable name="queryDepth" value="@{
            var query = context.Variables.GetValueOrDefault<string>("query");
            int depth = 0;
            int maxDepth = 0;
            foreach (char c in query) {
                if (c == '{') {
                    depth++;
                    maxDepth = Math.Max(maxDepth, depth);
                } else if (c == '}') {
                    depth--;
                }
            }
            return maxDepth;
        }" />

        <choose>
            <when condition="@(context.Variables.GetValueOrDefault<int>("queryDepth") > 10)">
                <return-response>
                    <set-status code="400" reason="Bad Request" />
                    <set-body>@{
                        return new JObject(
                            new JProperty("errors", new JArray(
                                new JObject(
                                    new JProperty("message", "Query exceeds maximum depth of 10"),
                                    new JProperty("extensions", new JObject(
                                        new JProperty("code", "QUERY_TOO_COMPLEX")
                                    ))
                                )
                            ))
                        ).ToString();
                    }</set-body>
                </return-response>
            </when>
        </choose>
    </inbound>
    <backend>
        <!-- Execute queries against required subgraphs in parallel -->
        <choose>
            <when condition="@(context.Variables.GetValueOrDefault<string>("requiredSubgraphs").Contains("users"))">
                <send-request mode="new" response-variable-name="usersResponse" timeout="30" ignore-error="true">
                    <set-url>{{users-subgraph}}/graphql</set-url>
                    <set-method>POST</set-method>
                    <set-header name="Content-Type" exists-action="override">
                        <value>application/json</value>
                    </set-header>
                    <set-body>@(context.Variables.GetValueOrDefault<JObject>("graphqlRequest").ToString())</set-body>
                </send-request>
            </when>
        </choose>

        <choose>
            <when condition="@(context.Variables.GetValueOrDefault<string>("requiredSubgraphs").Contains("products"))">
                <send-request mode="new" response-variable-name="productsResponse" timeout="30" ignore-error="true">
                    <set-url>{{products-subgraph}}/graphql</set-url>
                    <set-method>POST</set-method>
                    <set-header name="Content-Type" exists-action="override">
                        <value>application/json</value>
                    </set-header>
                    <set-body>@(context.Variables.GetValueOrDefault<JObject>("graphqlRequest").ToString())</set-body>
                </send-request>
            </when>
        </choose>

        <choose>
            <when condition="@(context.Variables.GetValueOrDefault<string>("requiredSubgraphs").Contains("orders"))">
                <send-request mode="new" response-variable-name="ordersResponse" timeout="30" ignore-error="true">
                    <set-url>{{orders-subgraph}}/graphql</set-url>
                    <set-method>POST</set-method>
                    <set-header name="Content-Type" exists-action="override">
                        <value>application/json</value>
                    </set-header>
                    <set-body>@(context.Variables.GetValueOrDefault<JObject>("graphqlRequest").ToString())</set-body>
                </send-request>
            </when>
        </choose>

        <choose>
            <when condition="@(context.Variables.GetValueOrDefault<string>("requiredSubgraphs").Contains("reviews"))">
                <send-request mode="new" response-variable-name="reviewsResponse" timeout="30" ignore-error="true">
                    <set-url>{{reviews-subgraph}}/graphql</set-url>
                    <set-method>POST</set-method>
                    <set-header name="Content-Type" exists-action="override">
                        <value>application/json</value>
                    </set-header>
                    <set-body>@(context.Variables.GetValueOrDefault<JObject>("graphqlRequest").ToString())</set-body>
                </send-request>
            </when>
        </choose>
    </backend>
    <outbound>
        <base />
        <!-- Merge responses from all subgraphs -->
        <return-response>
            <set-status code="200" reason="OK" />
            <set-header name="Content-Type" exists-action="override">
                <value>application/json</value>
            </set-header>
            <set-body>@{
                var mergedData = new JObject();
                var errors = new JArray();

                // Helper to merge subgraph responses
                Action<string> mergeResponse = (varName) => {
                    if (context.Variables.ContainsKey(varName)) {
                        var response = (IResponse)context.Variables[varName];
                        if (response.StatusCode == 200) {
                            var body = response.Body.As<JObject>();
                            if (body["data"] != null) {
                                foreach (var prop in ((JObject)body["data"]).Properties()) {
                                    mergedData[prop.Name] = prop.Value;
                                }
                            }
                            if (body["errors"] != null) {
                                foreach (var error in (JArray)body["errors"]) {
                                    errors.Add(error);
                                }
                            }
                        }
                    }
                };

                mergeResponse("usersResponse");
                mergeResponse("productsResponse");
                mergeResponse("ordersResponse");
                mergeResponse("reviewsResponse");

                var result = new JObject(
                    new JProperty("data", mergedData)
                );

                if (errors.Count > 0) {
                    result["errors"] = errors;
                }

                return result.ToString();
            }</set-body>
        </return-response>
    </outbound>
    <on-error>
        <base />
        <return-response>
            <set-status code="500" reason="Internal Server Error" />
            <set-body>@{
                return new JObject(
                    new JProperty("errors", new JArray(
                        new JObject(
                            new JProperty("message", context.LastError.Message),
                            new JProperty("extensions", new JObject(
                                new JProperty("code", "INTERNAL_SERVER_ERROR")
                            ))
                        )
                    ))
                ).ToString();
            }</set-body>
        </return-response>
    </on-error>
</policies>
```

---

## API Creation and Implementation

### Step-by-Step API Creation

#### 1. Define OpenAPI Specification

Create a comprehensive OpenAPI 3.0 specification:

```yaml
openapi: 3.0.1
info:
  title: My API
  description: API description with markdown support
  version: 1.0.0
  contact:
    name: API Team
    email: api-team@example.com
  license:
    name: MIT
servers:
  - url: https://api.example.com/v1
    description: Production server
  - url: https://api-staging.example.com/v1
    description: Staging server

security:
  - bearerAuth: []
  - apiKeyAuth: []

paths:
  /resource:
    get:
      operationId: listResources
      tags:
        - Resources
      summary: List all resources
      description: Returns a paginated list of resources
      parameters:
        - $ref: '#/components/parameters/PageSize'
        - $ref: '#/components/parameters/PageToken'
      responses:
        '200':
          $ref: '#/components/responses/ResourceList'
        '401':
          $ref: '#/components/responses/Unauthorized'
        '500':
          $ref: '#/components/responses/InternalError'

components:
  securitySchemes:
    bearerAuth:
      type: http
      scheme: bearer
      bearerFormat: JWT
    apiKeyAuth:
      type: apiKey
      in: header
      name: X-API-Key

  parameters:
    PageSize:
      name: pageSize
      in: query
      schema:
        type: integer
        default: 20
        maximum: 100
    PageToken:
      name: pageToken
      in: query
      schema:
        type: string

  responses:
    ResourceList:
      description: List of resources
      content:
        application/json:
          schema:
            type: object
            properties:
              items:
                type: array
                items:
                  $ref: '#/components/schemas/Resource'
              nextPageToken:
                type: string
    Unauthorized:
      description: Authentication required
      content:
        application/json:
          schema:
            $ref: '#/components/schemas/Error'
    InternalError:
      description: Internal server error
      content:
        application/json:
          schema:
            $ref: '#/components/schemas/Error'

  schemas:
    Resource:
      type: object
      properties:
        id:
          type: string
        name:
          type: string
        createdAt:
          type: string
          format: date-time
    Error:
      type: object
      properties:
        code:
          type: string
        message:
          type: string
```

#### 2. Create API in Azure Portal

**Using Azure CLI:**

```bash
# Create API Management instance
az apim create \
  --name my-apim-instance \
  --resource-group my-resource-group \
  --location eastus \
  --publisher-name "My Company" \
  --publisher-email admin@example.com \
  --sku-name Developer

# Import API from OpenAPI specification
az apim api import \
  --resource-group my-resource-group \
  --service-name my-apim-instance \
  --path my-api \
  --specification-format OpenApi \
  --specification-path ./openapi.yaml \
  --api-id my-api-v1 \
  --display-name "My API v1"

# Set API policies
az apim api operation policy set \
  --resource-group my-resource-group \
  --service-name my-apim-instance \
  --api-id my-api-v1 \
  --operation-id listResources \
  --policy-xml-path ./policy.xml
```

**Using ARM Template:**

```json
{
  "$schema": "https://schema.management.azure.com/schemas/2019-04-01/deploymentTemplate.json#",
  "contentVersion": "1.0.0.0",
  "parameters": {
    "apimServiceName": {
      "type": "string"
    },
    "apiName": {
      "type": "string"
    }
  },
  "resources": [
    {
      "type": "Microsoft.ApiManagement/service/apis",
      "apiVersion": "2021-08-01",
      "name": "[concat(parameters('apimServiceName'), '/', parameters('apiName'))]",
      "properties": {
        "displayName": "My API",
        "description": "API description",
        "serviceUrl": "https://backend.example.com",
        "path": "my-api",
        "protocols": ["https"],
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
      "name": "[concat(parameters('apimServiceName'), '/', parameters('apiName'), '/listResources')]",
      "dependsOn": [
        "[resourceId('Microsoft.ApiManagement/service/apis', parameters('apimServiceName'), parameters('apiName'))]"
      ],
      "properties": {
        "displayName": "List Resources",
        "method": "GET",
        "urlTemplate": "/resources",
        "description": "Returns a paginated list of resources"
      }
    }
  ]
}
```

#### 3. Configure Backend Service

```xml
<policies>
    <inbound>
        <base />
        <set-backend-service base-url="https://backend.example.com/api" />
        <authentication-managed-identity resource="https://backend.example.com" />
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

### Versioning Strategies

#### URL Path Versioning

```yaml
paths:
  /v1/resources:
    get:
      operationId: listResourcesV1
  /v2/resources:
    get:
      operationId: listResourcesV2
```

#### Header Versioning

```xml
<policies>
    <inbound>
        <base />
        <set-variable name="apiVersion" value="@(context.Request.Headers.GetValueOrDefault("Api-Version", "1.0"))" />
        <choose>
            <when condition="@(context.Variables.GetValueOrDefault<string>("apiVersion") == "2.0")">
                <set-backend-service base-url="{{backend-v2}}" />
            </when>
            <otherwise>
                <set-backend-service base-url="{{backend-v1}}" />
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
        <set-variable name="apiVersion" value="@(context.Request.Url.Query.GetValueOrDefault("api-version", "2021-01-01"))" />
        <choose>
            <when condition="@(context.Variables.GetValueOrDefault<string>("apiVersion").CompareTo("2022-01-01") >= 0)">
                <rewrite-uri template="/v2{context.Request.Url.Path}" />
            </when>
        </choose>
    </inbound>
</policies>
```

---

## Testing Strategies

### Unit Testing Policies

**Policy Test Framework (C#):**

```csharp
using Microsoft.Azure.ApiManagement.PolicyToolkit;
using Xunit;

public class PolicyTests
{
    [Fact]
    public async Task RateLimiting_ShouldBlockExcessiveRequests()
    {
        // Arrange
        var policy = @"
            <policies>
                <inbound>
                    <rate-limit-by-key
                        calls=""5""
                        renewal-period=""60""
                        counter-key=""@(context.Subscription.Id)"" />
                </inbound>
            </policies>";

        var context = new MockPolicyContext()
            .WithSubscriptionId("sub-123")
            .Build();

        var executor = new PolicyExecutor();

        // Act & Assert
        for (int i = 0; i < 5; i++)
        {
            var result = await executor.ExecuteAsync(policy, context);
            Assert.Equal(200, result.StatusCode);
        }

        var blockedResult = await executor.ExecuteAsync(policy, context);
        Assert.Equal(429, blockedResult.StatusCode);
    }

    [Fact]
    public async Task JwtValidation_ShouldRejectInvalidToken()
    {
        // Arrange
        var policy = @"
            <policies>
                <inbound>
                    <validate-jwt
                        header-name=""Authorization""
                        failed-validation-httpcode=""401"">
                        <issuer-signing-keys>
                            <key>{{signing-key}}</key>
                        </issuer-signing-keys>
                        <issuers>
                            <issuer>https://auth.example.com</issuer>
                        </issuers>
                    </validate-jwt>
                </inbound>
            </policies>";

        var context = new MockPolicyContext()
            .WithHeader("Authorization", "Bearer invalid-token")
            .WithNamedValue("signing-key", "test-key")
            .Build();

        var executor = new PolicyExecutor();

        // Act
        var result = await executor.ExecuteAsync(policy, context);

        // Assert
        Assert.Equal(401, result.StatusCode);
    }

    [Fact]
    public async Task ResponseTransformation_ShouldAddCustomHeaders()
    {
        // Arrange
        var policy = @"
            <policies>
                <outbound>
                    <set-header name=""X-Custom-Header"" exists-action=""override"">
                        <value>custom-value</value>
                    </set-header>
                </outbound>
            </policies>";

        var context = new MockPolicyContext()
            .WithBackendResponse(200, "{}")
            .Build();

        var executor = new PolicyExecutor();

        // Act
        var result = await executor.ExecuteAsync(policy, context);

        // Assert
        Assert.Equal("custom-value", result.Headers["X-Custom-Header"]);
    }
}
```

### Integration Testing with Postman

**Collection Structure:**

```json
{
  "info": {
    "name": "API Integration Tests",
    "schema": "https://schema.getpostman.com/json/collection/v2.1.0/collection.json"
  },
  "item": [
    {
      "name": "Authentication Tests",
      "item": [
        {
          "name": "Valid API Key",
          "event": [
            {
              "listen": "test",
              "script": {
                "exec": [
                  "pm.test('Status code is 200', function() {",
                  "    pm.response.to.have.status(200);",
                  "});",
                  "",
                  "pm.test('Response has data', function() {",
                  "    var jsonData = pm.response.json();",
                  "    pm.expect(jsonData).to.have.property('data');",
                  "});"
                ]
              }
            }
          ],
          "request": {
            "method": "GET",
            "header": [
              {
                "key": "Ocp-Apim-Subscription-Key",
                "value": "{{api-key}}"
              }
            ],
            "url": {
              "raw": "{{base-url}}/resources",
              "host": ["{{base-url}}"],
              "path": ["resources"]
            }
          }
        },
        {
          "name": "Invalid API Key",
          "event": [
            {
              "listen": "test",
              "script": {
                "exec": [
                  "pm.test('Status code is 401', function() {",
                  "    pm.response.to.have.status(401);",
                  "});",
                  "",
                  "pm.test('Error message is correct', function() {",
                  "    var jsonData = pm.response.json();",
                  "    pm.expect(jsonData.message).to.include('invalid');",
                  "});"
                ]
              }
            }
          ],
          "request": {
            "method": "GET",
            "header": [
              {
                "key": "Ocp-Apim-Subscription-Key",
                "value": "invalid-key"
              }
            ],
            "url": {
              "raw": "{{base-url}}/resources",
              "host": ["{{base-url}}"],
              "path": ["resources"]
            }
          }
        }
      ]
    },
    {
      "name": "Rate Limiting Tests",
      "item": [
        {
          "name": "Rate Limit Enforcement",
          "event": [
            {
              "listen": "test",
              "script": {
                "exec": [
                  "// Run this test in a loop",
                  "const iteration = pm.info.iteration;",
                  "",
                  "if (iteration < 10) {",
                  "    pm.test(`Request ${iteration + 1} succeeds`, function() {",
                  "        pm.response.to.have.status(200);",
                  "    });",
                  "} else {",
                  "    pm.test('Rate limit triggered', function() {",
                  "        pm.response.to.have.status(429);",
                  "    });",
                  "    ",
                  "    pm.test('Retry-After header present', function() {",
                  "        pm.response.to.have.header('Retry-After');",
                  "    });",
                  "}"
                ]
              }
            }
          ],
          "request": {
            "method": "GET",
            "header": [
              {
                "key": "Ocp-Apim-Subscription-Key",
                "value": "{{api-key}}"
              }
            ],
            "url": {
              "raw": "{{base-url}}/resources",
              "host": ["{{base-url}}"],
              "path": ["resources"]
            }
          }
        }
      ]
    }
  ]
}
```

### Load Testing with JMeter

**JMeter Test Plan Structure:**

```xml
<?xml version="1.0" encoding="UTF-8"?>
<jmeterTestPlan version="1.2">
  <hashTree>
    <TestPlan guiclass="TestPlanGui" testname="API Load Test">
      <elementProp name="TestPlan.user_defined_variables" elementType="Arguments">
        <collectionProp name="Arguments.arguments">
          <elementProp name="BASE_URL" elementType="Argument">
            <stringProp name="Argument.name">BASE_URL</stringProp>
            <stringProp name="Argument.value">api.example.com</stringProp>
          </elementProp>
          <elementProp name="API_KEY" elementType="Argument">
            <stringProp name="Argument.name">API_KEY</stringProp>
            <stringProp name="Argument.value">${__P(apiKey)}</stringProp>
          </elementProp>
        </collectionProp>
      </elementProp>
    </TestPlan>
    <hashTree>
      <ThreadGroup guiclass="ThreadGroupGui" testname="Concurrent Users">
        <intProp name="ThreadGroup.num_threads">100</intProp>
        <intProp name="ThreadGroup.ramp_time">60</intProp>
        <boolProp name="ThreadGroup.scheduler">true</boolProp>
        <stringProp name="ThreadGroup.duration">300</stringProp>
      </ThreadGroup>
      <hashTree>
        <HTTPSamplerProxy guiclass="HttpTestSampleGui" testname="GET Resources">
          <stringProp name="HTTPSampler.domain">${BASE_URL}</stringProp>
          <stringProp name="HTTPSampler.port">443</stringProp>
          <stringProp name="HTTPSampler.protocol">https</stringProp>
          <stringProp name="HTTPSampler.path">/resources</stringProp>
          <stringProp name="HTTPSampler.method">GET</stringProp>
          <elementProp name="HTTPsampler.Headers" elementType="HeaderManager">
            <collectionProp name="HeaderManager.headers">
              <elementProp name="Ocp-Apim-Subscription-Key" elementType="Header">
                <stringProp name="Header.name">Ocp-Apim-Subscription-Key</stringProp>
                <stringProp name="Header.value">${API_KEY}</stringProp>
              </elementProp>
            </collectionProp>
          </elementProp>
        </HTTPSamplerProxy>
        <hashTree>
          <ResponseAssertion guiclass="AssertionGui" testname="Response Assertion">
            <collectionProp name="Asserion.test_strings">
              <stringProp name="49586">200</stringProp>
            </collectionProp>
            <intProp name="Assertion.test_type">8</intProp>
            <stringProp name="Assertion.test_field">Assertion.response_code</stringProp>
          </ResponseAssertion>
          <JSONPathAssertion guiclass="JSONPathAssertionGui" testname="JSON Assertion">
            <stringProp name="JSON_PATH">$.data</stringProp>
            <boolProp name="EXPECT_NULL">false</boolProp>
            <boolProp name="INVERT">false</boolProp>
          </JSONPathAssertion>
        </hashTree>
        <ResultCollector guiclass="SummaryReport" testname="Summary Report" />
        <ResultCollector guiclass="ViewResultsFullVisualizer" testname="View Results Tree" />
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

describe('API Consumer Tests', () => {
  const provider = new Pact({
    consumer: 'WebApp',
    provider: 'ResourceAPI',
    port: 1234
  });

  beforeAll(() => provider.setup());
  afterAll(() => provider.finalize());

  describe('GET /resources', () => {
    beforeEach(() => {
      return provider.addInteraction({
        state: 'resources exist',
        uponReceiving: 'a request for resources',
        withRequest: {
          method: 'GET',
          path: '/resources',
          headers: {
            'Accept': 'application/json',
            'Ocp-Apim-Subscription-Key': like('valid-key')
          }
        },
        willRespondWith: {
          status: 200,
          headers: {
            'Content-Type': 'application/json'
          },
          body: {
            data: eachLike({
              id: like('123'),
              name: like('Resource Name'),
              createdAt: like('2024-01-01T00:00:00Z')
            }),
            pagination: {
              total: like(100),
              page: like(1),
              pageSize: like(20)
            }
          }
        }
      });
    });

    it('returns resources', async () => {
      const response = await fetch('http://localhost:1234/resources', {
        headers: {
          'Accept': 'application/json',
          'Ocp-Apim-Subscription-Key': 'test-key'
        }
      });

      expect(response.status).toBe(200);
      const data = await response.json();
      expect(data).toHaveProperty('data');
      expect(Array.isArray(data.data)).toBe(true);
    });
  });
});
```

---

## API Policies

### Security Policies

#### JWT Validation with Role-Based Access

```xml
<policies>
    <inbound>
        <base />
        <validate-jwt header-name="Authorization"
                      failed-validation-httpcode="401"
                      failed-validation-error-message="Invalid or missing token"
                      require-expiration-time="true"
                      require-signed-tokens="true">
            <openid-config url="https://login.microsoftonline.com/{{tenant-id}}/v2.0/.well-known/openid-configuration" />
            <audiences>
                <audience>{{api-audience}}</audience>
            </audiences>
            <issuers>
                <issuer>https://login.microsoftonline.com/{{tenant-id}}/v2.0</issuer>
            </issuers>
            <required-claims>
                <claim name="roles" match="any">
                    <value>API.Read</value>
                    <value>API.Write</value>
                </claim>
            </required-claims>
        </validate-jwt>

        <!-- Extract and validate specific roles for operations -->
        <set-variable name="userRoles" value="@{
            var jwt = context.Request.Headers.GetValueOrDefault("Authorization", "").Replace("Bearer ", "");
            var handler = new System.IdentityModel.Tokens.Jwt.JwtSecurityTokenHandler();
            var token = handler.ReadJwtToken(jwt);
            var roles = token.Claims.Where(c => c.Type == "roles").Select(c => c.Value);
            return string.Join(",", roles);
        }" />

        <!-- Check write permission for POST/PUT/DELETE -->
        <choose>
            <when condition="@(new[] { "POST", "PUT", "DELETE", "PATCH" }.Contains(context.Request.Method))">
                <choose>
                    <when condition="@(!context.Variables.GetValueOrDefault<string>("userRoles").Contains("API.Write"))">
                        <return-response>
                            <set-status code="403" reason="Forbidden" />
                            <set-body>@{
                                return new JObject(
                                    new JProperty("error", "Insufficient permissions"),
                                    new JProperty("required", "API.Write")
                                ).ToString();
                            }</set-body>
                        </return-response>
                    </when>
                </choose>
            </when>
        </choose>
    </inbound>
</policies>
```

#### API Key Validation

```xml
<policies>
    <inbound>
        <base />
        <set-variable name="apiKey" value="@(context.Request.Headers.GetValueOrDefault("X-API-Key", ""))" />

        <!-- Validate against stored keys -->
        <choose>
            <when condition="@(string.IsNullOrEmpty(context.Variables.GetValueOrDefault<string>("apiKey")))">
                <return-response>
                    <set-status code="401" reason="Unauthorized" />
                    <set-body>@{
                        return new JObject(
                            new JProperty("error", "API key is required"),
                            new JProperty("header", "X-API-Key")
                        ).ToString();
                    }</set-body>
                </return-response>
            </when>
        </choose>

        <!-- Lookup API key in cache or backend -->
        <cache-lookup-value key="@($"apikey-{context.Variables["apiKey"]}")" variable-name="keyData" />

        <choose>
            <when condition="@(!context.Variables.ContainsKey("keyData"))">
                <!-- Validate against backend -->
                <send-request mode="new" response-variable-name="keyValidation" timeout="10" ignore-error="false">
                    <set-url>{{key-validation-service}}/validate</set-url>
                    <set-method>POST</set-method>
                    <set-header name="Content-Type" exists-action="override">
                        <value>application/json</value>
                    </set-header>
                    <set-body>@{
                        return new JObject(
                            new JProperty("apiKey", context.Variables["apiKey"])
                        ).ToString();
                    }</set-body>
                </send-request>

                <choose>
                    <when condition="@(((IResponse)context.Variables["keyValidation"]).StatusCode != 200)">
                        <return-response>
                            <set-status code="401" reason="Unauthorized" />
                            <set-body>@{
                                return new JObject(
                                    new JProperty("error", "Invalid API key")
                                ).ToString();
                            }</set-body>
                        </return-response>
                    </when>
                    <otherwise>
                        <!-- Cache the validated key data -->
                        <set-variable name="keyData" value="@(((IResponse)context.Variables["keyValidation"]).Body.As<JObject>())" />
                        <cache-store-value key="@($"apikey-{context.Variables["apiKey"]}")"
                                          value="@(context.Variables.GetValueOrDefault<JObject>("keyData").ToString())"
                                          duration="3600" />
                    </otherwise>
                </choose>
            </when>
        </choose>
    </inbound>
</policies>
```

#### IP Filtering

```xml
<policies>
    <inbound>
        <base />
        <ip-filter action="allow">
            <!-- Corporate network -->
            <address-range from="10.0.0.0" to="10.255.255.255" />
            <!-- Specific partner IPs -->
            <address>203.0.113.50</address>
            <address>198.51.100.25</address>
        </ip-filter>

        <!-- Additional conditional IP filtering -->
        <choose>
            <when condition="@(context.Request.Url.Path.Contains("/admin"))">
                <ip-filter action="allow">
                    <!-- Admin endpoints only from specific IPs -->
                    <address-range from="10.10.0.0" to="10.10.0.255" />
                </ip-filter>
            </when>
        </choose>
    </inbound>
</policies>
```

#### Mutual TLS (mTLS)

```xml
<policies>
    <inbound>
        <base />
        <choose>
            <when condition="@(context.Request.Certificate == null)">
                <return-response>
                    <set-status code="403" reason="Forbidden" />
                    <set-body>Client certificate required</set-body>
                </return-response>
            </when>
            <when condition="@(!context.Request.Certificate.Verify())">
                <return-response>
                    <set-status code="403" reason="Forbidden" />
                    <set-body>Invalid client certificate</set-body>
                </return-response>
            </when>
            <when condition="@(context.Request.Certificate.NotAfter < DateTime.UtcNow)">
                <return-response>
                    <set-status code="403" reason="Forbidden" />
                    <set-body>Client certificate has expired</set-body>
                </return-response>
            </when>
        </choose>

        <!-- Validate certificate thumbprint -->
        <set-variable name="thumbprint" value="@(context.Request.Certificate.Thumbprint)" />
        <choose>
            <when condition="@(!new[] { "{{allowed-thumbprint-1}}", "{{allowed-thumbprint-2}}" }.Contains(context.Variables.GetValueOrDefault<string>("thumbprint")))">
                <return-response>
                    <set-status code="403" reason="Forbidden" />
                    <set-body>Certificate not authorized</set-body>
                </return-response>
            </when>
        </choose>

        <!-- Extract client ID from certificate -->
        <set-variable name="clientId" value="@{
            var cert = context.Request.Certificate;
            var cn = cert.Subject.Split(',')
                .Select(s => s.Trim())
                .FirstOrDefault(s => s.StartsWith("CN="));
            return cn?.Substring(3) ?? "unknown";
        }" />
    </inbound>
</policies>
```

### Rate Limiting Policies

#### Basic Rate Limiting

```xml
<policies>
    <inbound>
        <base />
        <!-- Global rate limit -->
        <rate-limit calls="1000" renewal-period="60" />

        <!-- Per-subscription rate limit -->
        <rate-limit-by-key calls="100"
                          renewal-period="60"
                          counter-key="@(context.Subscription.Id)"
                          increment-condition="@(context.Response.StatusCode >= 200 && context.Response.StatusCode < 300)" />
    </inbound>
    <outbound>
        <base />
        <!-- Add rate limit headers -->
        <set-header name="X-RateLimit-Limit" exists-action="override">
            <value>100</value>
        </set-header>
        <set-header name="X-RateLimit-Remaining" exists-action="override">
            <value>@(context.Response.Headers.GetValueOrDefault("X-RateLimit-Remaining", "0"))</value>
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
        <set-variable name="tier" value="@(context.Product.Name.ToLower())" />

        <choose>
            <when condition="@(context.Variables.GetValueOrDefault<string>("tier") == "premium")">
                <rate-limit-by-key calls="10000"
                                  renewal-period="60"
                                  counter-key="@(context.Subscription.Id)" />
                <quota-by-key calls="1000000"
                             renewal-period="2592000"
                             counter-key="@(context.Subscription.Id)" />
            </when>
            <when condition="@(context.Variables.GetValueOrDefault<string>("tier") == "standard")">
                <rate-limit-by-key calls="1000"
                                  renewal-period="60"
                                  counter-key="@(context.Subscription.Id)" />
                <quota-by-key calls="100000"
                             renewal-period="2592000"
                             counter-key="@(context.Subscription.Id)" />
            </when>
            <otherwise>
                <!-- Free tier -->
                <rate-limit-by-key calls="100"
                                  renewal-period="60"
                                  counter-key="@(context.Subscription.Id)" />
                <quota-by-key calls="1000"
                             renewal-period="2592000"
                             counter-key="@(context.Subscription.Id)" />
            </otherwise>
        </choose>
    </inbound>
</policies>
```

#### Dynamic Rate Limiting

```xml
<policies>
    <inbound>
        <base />
        <!-- Lookup client-specific limits from cache/backend -->
        <cache-lookup-value key="@($"limits-{context.Subscription.Id}")" variable-name="clientLimits" />

        <choose>
            <when condition="@(!context.Variables.ContainsKey("clientLimits"))">
                <!-- Fetch from backend -->
                <send-request mode="new" response-variable-name="limitsResponse" timeout="5" ignore-error="true">
                    <set-url>@($"{{limits-service}}/clients/{context.Subscription.Id}/limits")</set-url>
                    <set-method>GET</set-method>
                </send-request>

                <choose>
                    <when condition="@(((IResponse)context.Variables["limitsResponse"]).StatusCode == 200)">
                        <set-variable name="clientLimits" value="@(((IResponse)context.Variables["limitsResponse"]).Body.As<JObject>())" />
                        <cache-store-value key="@($"limits-{context.Subscription.Id}")"
                                          value="@(((JObject)context.Variables["clientLimits"]).ToString())"
                                          duration="300" />
                    </when>
                    <otherwise>
                        <!-- Default limits -->
                        <set-variable name="clientLimits" value="@(new JObject(
                            new JProperty("rateLimit", 100),
                            new JProperty("quotaLimit", 10000)
                        ))" />
                    </otherwise>
                </choose>
            </when>
        </choose>

        <!-- Apply dynamic limits -->
        <rate-limit-by-key
            calls="@(((JObject)context.Variables["clientLimits"])["rateLimit"].Value<int>())"
            renewal-period="60"
            counter-key="@(context.Subscription.Id)" />
    </inbound>
</policies>
```

### Caching Policies

#### Response Caching

```xml
<policies>
    <inbound>
        <base />
        <cache-lookup vary-by-developer="false"
                      vary-by-developer-groups="false"
                      caching-type="internal"
                      downstream-caching-type="public"
                      must-revalidate="true">
            <vary-by-header>Accept</vary-by-header>
            <vary-by-header>Accept-Language</vary-by-header>
            <vary-by-query-parameter>version</vary-by-query-parameter>
        </cache-lookup>
    </inbound>
    <outbound>
        <base />
        <cache-store duration="3600" />
        <set-header name="Cache-Control" exists-action="override">
            <value>public, max-age=3600</value>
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
                <cache-lookup vary-by-developer="true" vary-by-developer-groups="false">
                    <vary-by-query-parameter>*</vary-by-query-parameter>
                </cache-lookup>
            </when>
        </choose>
    </inbound>
    <outbound>
        <base />
        <choose>
            <when condition="@(context.Request.Method == "GET" && context.Response.StatusCode == 200)">
                <!-- Dynamic cache duration based on content type -->
                <set-variable name="cacheDuration" value="@{
                    var contentType = context.Response.Headers.GetValueOrDefault("Content-Type", "");
                    if (contentType.Contains("image")) return 86400; // 1 day for images
                    if (contentType.Contains("json")) return 300; // 5 min for JSON
                    return 60; // 1 min default
                }" />
                <cache-store duration="@(context.Variables.GetValueOrDefault<int>("cacheDuration"))" />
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
                <origin>https://app.example.com</origin>
                <origin>https://admin.example.com</origin>
            </allowed-origins>
            <allowed-methods preflight-result-max-age="600">
                <method>GET</method>
                <method>POST</method>
                <method>PUT</method>
                <method>DELETE</method>
                <method>PATCH</method>
                <method>OPTIONS</method>
            </allowed-methods>
            <allowed-headers>
                <header>Content-Type</header>
                <header>Authorization</header>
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

### Product and Subscription Setup

**Create Product for External Vendors:**

```bash
# Create product
az apim product create \
  --resource-group my-resource-group \
  --service-name my-apim \
  --product-id vendor-product \
  --display-name "Vendor API Access" \
  --description "API access for external vendors" \
  --subscription-required true \
  --approval-required true \
  --subscriptions-limit 5 \
  --state published

# Add API to product
az apim product api add \
  --resource-group my-resource-group \
  --service-name my-apim \
  --product-id vendor-product \
  --api-id my-api-v1

# Create subscription for vendor
az apim subscription create \
  --resource-group my-resource-group \
  --service-name my-apim \
  --subscription-id vendor-acme-sub \
  --display-name "ACME Corp Subscription" \
  --product-id vendor-product \
  --state active
```

### OAuth 2.0 Client Credentials Flow

**Authorization Server Configuration:**

```xml
<policies>
    <inbound>
        <base />
        <!-- Validate OAuth 2.0 token from vendor's identity provider -->
        <validate-jwt header-name="Authorization"
                      failed-validation-httpcode="401"
                      require-expiration-time="true"
                      require-signed-tokens="true">
            <openid-config url="https://vendor-idp.example.com/.well-known/openid-configuration" />
            <audiences>
                <audience>https://api.example.com</audience>
            </audiences>
            <required-claims>
                <claim name="scope" match="any">
                    <value>api.read</value>
                    <value>api.write</value>
                </claim>
            </required-claims>
        </validate-jwt>

        <!-- Extract vendor ID from token -->
        <set-variable name="vendorId" value="@{
            var jwt = context.Request.Headers.GetValueOrDefault("Authorization", "").Replace("Bearer ", "");
            var handler = new System.IdentityModel.Tokens.Jwt.JwtSecurityTokenHandler();
            var token = handler.ReadJwtToken(jwt);
            return token.Claims.FirstOrDefault(c => c.Type == "client_id")?.Value ?? "unknown";
        }" />

        <!-- Set vendor context for downstream services -->
        <set-header name="X-Vendor-Id" exists-action="override">
            <value>@(context.Variables.GetValueOrDefault<string>("vendorId"))</value>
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
    "productId": {
      "type": "string"
    },
    "rateLimit": {
      "type": "int",
      "defaultValue": 1000
    },
    "quotaLimit": {
      "type": "int",
      "defaultValue": 100000
    }
  },
  "variables": {
    "vendorId": "[toLower(replace(parameters('vendorName'), ' ', '-'))]",
    "subscriptionId": "[concat(variables('vendorId'), '-subscription')]"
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
        "state": "active"
      }
    },
    {
      "type": "Microsoft.ApiManagement/service/subscriptions",
      "apiVersion": "2021-08-01",
      "name": "[concat(parameters('apimServiceName'), '/', variables('subscriptionId'))]",
      "dependsOn": [
        "[resourceId('Microsoft.ApiManagement/service/users', parameters('apimServiceName'), variables('vendorId'))]"
      ],
      "properties": {
        "displayName": "[concat(parameters('vendorName'), ' Subscription')]",
        "scope": "[resourceId('Microsoft.ApiManagement/service/products', parameters('apimServiceName'), parameters('productId'))]",
        "ownerId": "[resourceId('Microsoft.ApiManagement/service/users', parameters('apimServiceName'), variables('vendorId'))]",
        "state": "active"
      }
    },
    {
      "type": "Microsoft.ApiManagement/service/namedValues",
      "apiVersion": "2021-08-01",
      "name": "[concat(parameters('apimServiceName'), '/', variables('vendorId'), '-rate-limit')]",
      "properties": {
        "displayName": "[concat(variables('vendorId'), '-rate-limit')]",
        "value": "[string(parameters('rateLimit'))]",
        "secret": false
      }
    },
    {
      "type": "Microsoft.ApiManagement/service/namedValues",
      "apiVersion": "2021-08-01",
      "name": "[concat(parameters('apimServiceName'), '/', variables('vendorId'), '-quota-limit')]",
      "properties": {
        "displayName": "[concat(variables('vendorId'), '-quota-limit')]",
        "value": "[string(parameters('quotaLimit'))]",
        "secret": false
      }
    }
  ],
  "outputs": {
    "vendorUserId": {
      "type": "string",
      "value": "[variables('vendorId')]"
    },
    "subscriptionId": {
      "type": "string",
      "value": "[variables('subscriptionId')]"
    }
  }
}
```

### Vendor-Specific Policies

```xml
<policies>
    <inbound>
        <base />
        <!-- Get vendor ID from subscription -->
        <set-variable name="vendorId" value="@{
            var subId = context.Subscription.Id;
            return subId.Split('-')[0]; // Extract vendor prefix
        }" />

        <!-- Apply vendor-specific rate limits -->
        <cache-lookup-value key="@($"vendor-limits-{context.Variables["vendorId"]}")" variable-name="vendorLimits" />

        <choose>
            <when condition="@(context.Variables.ContainsKey("vendorLimits"))">
                <set-variable name="limits" value="@(JObject.Parse(context.Variables.GetValueOrDefault<string>("vendorLimits")))" />
            </when>
            <otherwise>
                <!-- Default limits -->
                <set-variable name="limits" value="@(new JObject(
                    new JProperty("rateLimit", 100),
                    new JProperty("quotaLimit", 10000),
                    new JProperty("burstLimit", 50)
                ))" />
            </otherwise>
        </choose>

        <rate-limit-by-key
            calls="@(((JObject)context.Variables["limits"])["rateLimit"].Value<int>())"
            renewal-period="60"
            counter-key="@(context.Subscription.Id)" />

        <quota-by-key
            calls="@(((JObject)context.Variables["limits"])["quotaLimit"].Value<int>())"
            renewal-period="2592000"
            counter-key="@(context.Subscription.Id)" />

        <!-- Audit logging for vendor requests -->
        <log-to-eventhub logger-id="vendor-audit-logger">@{
            return new JObject(
                new JProperty("eventType", "VendorApiRequest"),
                new JProperty("vendorId", context.Variables["vendorId"]),
                new JProperty("subscriptionId", context.Subscription.Id),
                new JProperty("operationId", context.Operation.Id),
                new JProperty("requestId", context.RequestId),
                new JProperty("timestamp", DateTime.UtcNow.ToString("o")),
                new JProperty("clientIp", context.Request.IpAddress),
                new JProperty("method", context.Request.Method),
                new JProperty("url", context.Request.Url.ToString())
            ).ToString();
        }</log-to-eventhub>
    </inbound>
</policies>
```

### Vendor Usage Analytics

**Azure CLI Commands:**

```bash
# Get subscription usage for a specific vendor
az apim report list-by-subscription \
  --resource-group my-resource-group \
  --service-name my-apim \
  --filter "timestamp ge datetime'2024-01-01' and timestamp le datetime'2024-01-31'" \
  --query "[?contains(subscriptionId, 'acme')]"

# Get API calls by operation for vendor
az apim report list-by-operation \
  --resource-group my-resource-group \
  --service-name my-apim \
  --filter "timestamp ge datetime'2024-01-01'" \
  --top 100
```

---

## Data Lake Integration

### Event Hub Logging Configuration

**Azure CLI Setup:**

```bash
# Create Event Hub namespace
az eventhubs namespace create \
  --name apim-logs-eh \
  --resource-group my-resource-group \
  --location eastus \
  --sku Standard

# Create Event Hub
az eventhubs eventhub create \
  --name api-logs \
  --namespace-name apim-logs-eh \
  --resource-group my-resource-group \
  --partition-count 4 \
  --message-retention 7

# Create consumer group for Data Lake
az eventhubs eventhub consumer-group create \
  --name datalake-consumer \
  --eventhub-name api-logs \
  --namespace-name apim-logs-eh \
  --resource-group my-resource-group

# Get connection string
az eventhubs namespace authorization-rule keys list \
  --resource-group my-resource-group \
  --namespace-name apim-logs-eh \
  --name RootManageSharedAccessKey \
  --query primaryConnectionString \
  --output tsv
```

### APIM Logger Configuration

**ARM Template:**

```json
{
  "$schema": "https://schema.management.azure.com/schemas/2019-04-01/deploymentTemplate.json#",
  "contentVersion": "1.0.0.0",
  "parameters": {
    "apimServiceName": {
      "type": "string"
    },
    "eventHubNamespace": {
      "type": "string"
    },
    "eventHubName": {
      "type": "string"
    },
    "eventHubConnectionString": {
      "type": "securestring"
    }
  },
  "resources": [
    {
      "type": "Microsoft.ApiManagement/service/loggers",
      "apiVersion": "2021-08-01",
      "name": "[concat(parameters('apimServiceName'), '/datalake-logger')]",
      "properties": {
        "loggerType": "azureEventHub",
        "description": "Logger for Data Lake analytics",
        "credentials": {
          "name": "[parameters('eventHubName')]",
          "connectionString": "[parameters('eventHubConnectionString')]"
        },
        "isBuffered": true
      }
    }
  ]
}
```

### Comprehensive Logging Policy

```xml
<policies>
    <inbound>
        <base />
        <set-variable name="requestTimestamp" value="@(DateTime.UtcNow)" />
        <set-variable name="requestBody" value="@{
            try {
                return context.Request.Body.As<string>(preserveContent: true);
            } catch {
                return "";
            }
        }" />
    </inbound>
    <backend>
        <base />
    </backend>
    <outbound>
        <base />
        <set-variable name="responseTimestamp" value="@(DateTime.UtcNow)" />

        <!-- Log to Event Hub for Data Lake ingestion -->
        <log-to-eventhub logger-id="datalake-logger">@{
            var requestTime = context.Variables.GetValueOrDefault<DateTime>("requestTimestamp");
            var responseTime = context.Variables.GetValueOrDefault<DateTime>("responseTimestamp");
            var duration = (responseTime - requestTime).TotalMilliseconds;

            return new JObject(
                // Request metadata
                new JProperty("requestId", context.RequestId),
                new JProperty("timestamp", requestTime.ToString("o")),
                new JProperty("apiId", context.Api.Id),
                new JProperty("apiName", context.Api.Name),
                new JProperty("apiRevision", context.Api.Revision),
                new JProperty("operationId", context.Operation.Id),
                new JProperty("operationName", context.Operation.Name),
                new JProperty("productId", context.Product?.Id ?? ""),
                new JProperty("subscriptionId", context.Subscription?.Id ?? ""),

                // Request details
                new JProperty("request", new JObject(
                    new JProperty("method", context.Request.Method),
                    new JProperty("url", context.Request.Url.ToString()),
                    new JProperty("clientIp", context.Request.IpAddress),
                    new JProperty("headers", new JObject(
                        new JProperty("userAgent", context.Request.Headers.GetValueOrDefault("User-Agent", "")),
                        new JProperty("contentType", context.Request.Headers.GetValueOrDefault("Content-Type", "")),
                        new JProperty("contentLength", context.Request.Headers.GetValueOrDefault("Content-Length", "0"))
                    )),
                    new JProperty("bodySize", context.Variables.GetValueOrDefault<string>("requestBody").Length)
                )),

                // Response details
                new JProperty("response", new JObject(
                    new JProperty("statusCode", context.Response.StatusCode),
                    new JProperty("statusReason", context.Response.StatusReason),
                    new JProperty("headers", new JObject(
                        new JProperty("contentType", context.Response.Headers.GetValueOrDefault("Content-Type", "")),
                        new JProperty("contentLength", context.Response.Headers.GetValueOrDefault("Content-Length", "0"))
                    ))
                )),

                // Performance metrics
                new JProperty("metrics", new JObject(
                    new JProperty("durationMs", duration),
                    new JProperty("backendDurationMs", context.Elapsed.TotalMilliseconds - duration),
                    new JProperty("clientProtocol", context.Request.Url.Scheme)
                )),

                // Geographic data (if available)
                new JProperty("geo", new JObject(
                    new JProperty("region", context.Deployment.Region),
                    new JProperty("gateway", context.Deployment.GatewayId)
                ))
            ).ToString();
        }</log-to-eventhub>
    </outbound>
    <on-error>
        <base />
        <!-- Log errors for troubleshooting -->
        <log-to-eventhub logger-id="datalake-logger">@{
            return new JObject(
                new JProperty("requestId", context.RequestId),
                new JProperty("timestamp", DateTime.UtcNow.ToString("o")),
                new JProperty("eventType", "Error"),
                new JProperty("error", new JObject(
                    new JProperty("source", context.LastError.Source),
                    new JProperty("reason", context.LastError.Reason),
                    new JProperty("message", context.LastError.Message),
                    new JProperty("scope", context.LastError.Scope),
                    new JProperty("section", context.LastError.Section)
                )),
                new JProperty("apiId", context.Api.Id),
                new JProperty("operationId", context.Operation.Id),
                new JProperty("subscriptionId", context.Subscription?.Id ?? "")
            ).ToString();
        }</log-to-eventhub>
    </on-error>
</policies>
```

### Stream Analytics Query for Real-Time Processing

```sql
-- Real-time API metrics aggregation
WITH ApiMetrics AS (
    SELECT
        System.Timestamp() AS WindowEnd,
        apiName,
        operationName,
        subscriptionId,
        COUNT(*) AS RequestCount,
        AVG(CAST(metrics.durationMs AS float)) AS AvgDuration,
        MAX(CAST(metrics.durationMs AS float)) AS MaxDuration,
        MIN(CAST(metrics.durationMs AS float)) AS MinDuration,
        SUM(CASE WHEN response.statusCode >= 200 AND response.statusCode < 300 THEN 1 ELSE 0 END) AS SuccessCount,
        SUM(CASE WHEN response.statusCode >= 400 AND response.statusCode < 500 THEN 1 ELSE 0 END) AS ClientErrorCount,
        SUM(CASE WHEN response.statusCode >= 500 THEN 1 ELSE 0 END) AS ServerErrorCount
    FROM
        ApiLogsInput TIMESTAMP BY timestamp
    GROUP BY
        apiName,
        operationName,
        subscriptionId,
        TumblingWindow(minute, 1)
)

-- Output to Data Lake
SELECT
    *
INTO
    DataLakeOutput
FROM
    ApiMetrics;

-- Output anomalies to alert stream
SELECT
    WindowEnd,
    apiName,
    operationName,
    RequestCount,
    AvgDuration,
    'High Latency' AS AlertType
INTO
    AlertOutput
FROM
    ApiMetrics
WHERE
    AvgDuration > 5000  -- Alert if average > 5 seconds

UNION

SELECT
    WindowEnd,
    apiName,
    operationName,
    RequestCount,
    CAST(ServerErrorCount AS float) / RequestCount * 100 AS ErrorRate,
    'High Error Rate' AS AlertType
INTO
    AlertOutput
FROM
    ApiMetrics
WHERE
    CAST(ServerErrorCount AS float) / RequestCount > 0.05;  -- Alert if error rate > 5%
```

### Data Lake Storage Structure

**Recommended Folder Structure:**

```
/api-analytics/
  /raw/
    /year=2024/
      /month=01/
        /day=15/
          /hour=10/
            api-logs-001.json
            api-logs-002.json
  /processed/
    /daily-aggregates/
      /year=2024/
        /month=01/
          daily-metrics-2024-01-15.parquet
    /vendor-usage/
      /vendor=acme/
        /year=2024/
          usage-2024-01.parquet
  /curated/
    /api-performance/
      performance-summary.parquet
    /vendor-analytics/
      vendor-summary.parquet
```

### Synapse Analytics Integration

**External Table Definition:**

```sql
-- Create external data source
CREATE EXTERNAL DATA SOURCE ApiAnalyticsDataLake
WITH (
    TYPE = HADOOP,
    LOCATION = 'abfss://api-analytics@mydatalake.dfs.core.windows.net'
);

-- Create external file format
CREATE EXTERNAL FILE FORMAT JsonFormat
WITH (
    FORMAT_TYPE = JSON,
    DATA_COMPRESSION = 'org.apache.hadoop.io.compress.GzipCodec'
);

-- Create external table for raw logs
CREATE EXTERNAL TABLE raw.ApiLogs (
    requestId NVARCHAR(100),
    timestamp DATETIME2,
    apiId NVARCHAR(100),
    apiName NVARCHAR(200),
    operationId NVARCHAR(100),
    operationName NVARCHAR(200),
    subscriptionId NVARCHAR(100),
    request NVARCHAR(MAX),
    response NVARCHAR(MAX),
    metrics NVARCHAR(MAX)
)
WITH (
    LOCATION = '/raw/',
    DATA_SOURCE = ApiAnalyticsDataLake,
    FILE_FORMAT = JsonFormat
);

-- Create materialized view for common queries
CREATE MATERIALIZED VIEW analytics.DailyApiMetrics
AS
SELECT
    CAST(timestamp AS DATE) AS Date,
    apiName,
    operationName,
    COUNT(*) AS TotalRequests,
    AVG(CAST(JSON_VALUE(metrics, '$.durationMs') AS FLOAT)) AS AvgDurationMs,
    SUM(CASE
        WHEN CAST(JSON_VALUE(response, '$.statusCode') AS INT) BETWEEN 200 AND 299
        THEN 1 ELSE 0
    END) AS SuccessfulRequests,
    SUM(CASE
        WHEN CAST(JSON_VALUE(response, '$.statusCode') AS INT) >= 500
        THEN 1 ELSE 0
    END) AS ServerErrors
FROM raw.ApiLogs
GROUP BY
    CAST(timestamp AS DATE),
    apiName,
    operationName;
```

### Power BI Dashboard Queries

**API Performance Dashboard:**

```sql
-- Overall API health metrics
SELECT
    FORMAT(timestamp, 'yyyy-MM-dd HH:00') AS Hour,
    apiName,
    COUNT(*) AS Requests,
    AVG(CAST(JSON_VALUE(metrics, '$.durationMs') AS FLOAT)) AS AvgLatency,
    PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY CAST(JSON_VALUE(metrics, '$.durationMs') AS FLOAT)) AS P95Latency,
    SUM(CASE WHEN CAST(JSON_VALUE(response, '$.statusCode') AS INT) >= 500 THEN 1 ELSE 0 END) * 100.0 / COUNT(*) AS ErrorRate
FROM raw.ApiLogs
WHERE timestamp >= DATEADD(day, -7, GETDATE())
GROUP BY FORMAT(timestamp, 'yyyy-MM-dd HH:00'), apiName
ORDER BY Hour, apiName;

-- Vendor usage analysis
SELECT
    subscriptionId AS Vendor,
    COUNT(*) AS TotalCalls,
    COUNT(DISTINCT CAST(timestamp AS DATE)) AS ActiveDays,
    AVG(CAST(JSON_VALUE(metrics, '$.durationMs') AS FLOAT)) AS AvgLatency,
    SUM(CASE WHEN CAST(JSON_VALUE(response, '$.statusCode') AS INT) BETWEEN 200 AND 299 THEN 1 ELSE 0 END) * 100.0 / COUNT(*) AS SuccessRate
FROM raw.ApiLogs
WHERE timestamp >= DATEADD(month, -1, GETDATE())
GROUP BY subscriptionId
ORDER BY TotalCalls DESC;

-- API operation breakdown
SELECT
    operationName,
    COUNT(*) AS Calls,
    AVG(CAST(JSON_VALUE(metrics, '$.durationMs') AS FLOAT)) AS AvgLatency,
    MAX(CAST(JSON_VALUE(metrics, '$.durationMs') AS FLOAT)) AS MaxLatency,
    SUM(CAST(JSON_VALUE(request, '$.bodySize') AS BIGINT)) AS TotalRequestBytes,
    SUM(CAST(JSON_VALUE(response, '$.headers.contentLength') AS BIGINT)) AS TotalResponseBytes
FROM raw.ApiLogs
WHERE timestamp >= DATEADD(day, -30, GETDATE())
GROUP BY operationName
ORDER BY Calls DESC;
```

---

## Best Practices Summary

### Security
- Always use HTTPS
- Implement defense in depth (multiple authentication layers)
- Rotate API keys and certificates regularly
- Use managed identities for backend authentication
- Enable WAF for additional protection
- Implement proper CORS policies
- Log security events for audit

### Performance
- Implement response caching where appropriate
- Use conditional caching based on content type
- Configure appropriate timeouts
- Implement circuit breakers for resilience
- Use connection pooling for backends
- Monitor and optimize policy execution time

### Operations
- Use infrastructure as code (ARM templates, Bicep, Terraform)
- Implement comprehensive logging
- Set up alerts for anomalies
- Use named values for configuration
- Version your APIs properly
- Document APIs thoroughly in developer portal

### Vendor Management
- Implement tiered products for different vendor needs
- Set up proper rate limiting and quotas
- Enable usage analytics
- Automate vendor onboarding
- Provide self-service through developer portal
- Regular review of vendor usage patterns

---

## Additional Resources

- [Azure API Management Documentation](https://docs.microsoft.com/azure/api-management/)
- [API Management Policies Reference](https://docs.microsoft.com/azure/api-management/api-management-policies)
- [OpenAPI Specification](https://swagger.io/specification/)
- [Azure Event Hubs Documentation](https://docs.microsoft.com/azure/event-hubs/)
- [Azure Synapse Analytics](https://docs.microsoft.com/azure/synapse-analytics/)
