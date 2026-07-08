/* MASTER DATA EXTRACTION - JSON
   Target: New Orleans Restaurants (2018)
*/


WITH postal_code_stats AS (
    -- 1. Calculate Median Stars per Postal Code
    SELECT 
        j->>'postal_code' AS postal_code,
        PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY (j->>'stars')::numeric) AS median_stars_in_zip
    FROM public.business
    WHERE j->>'city' = 'New Orleans' 
      AND j->>'categories' LIKE '%Restaurants%'
    GROUP BY j->>'postal_code'
),
zip_review_volume AS (
    -- Calculate total reviews per zip and the cross-zip average
    SELECT 
        postal_code,
        total_zip_reviews,
        AVG(total_zip_reviews) OVER () as avg_reviews_across_all_zips
    FROM (
        SELECT j->>'postal_code' AS postal_code, SUM((j->>'review_count')::int) AS total_zip_reviews
        FROM public.business
        WHERE j->>'city' = 'New Orleans' AND j->>'categories' LIKE '%Restaurants%'
        GROUP BY j->>'postal_code'
    ) sub
),
business_photo_stats AS (
    -- 2. Photo Counts (Food vs Ambience)
    SELECT 
        j->>'business_id' AS business_id,
        COUNT(*) AS total_photos,
        SUM(CASE WHEN j->>'label' = 'food' THEN 1 ELSE 0 END) AS photo_count_food,
        SUM(CASE WHEN j->>'label' IN ('inside', 'outside') THEN 1 ELSE 0 END) AS photo_count_ambience
    FROM public.photo
    GROUP BY j->>'business_id'
),
checkin_counts AS (
    -- 3. Check-ins
    SELECT 
        j->>'business_id' AS business_id, 
        (LENGTH(j->>'date') - LENGTH(REPLACE(j->>'date', ',', '')) + 1) AS historical_checkin_count
    FROM public.checkin
),
user_rating_stats AS (
    -- 4. User Rating Volatility & Polarization
    SELECT 
        j->>'user_id' AS user_id,
        STDDEV((j->>'stars')::numeric) AS user_rating_volatility,
        SUM(CASE WHEN (j->>'stars')::numeric = 5 THEN 1.0 ELSE 0.0 END) / COUNT(*) AS pct_5_star_reviews,
        SUM(CASE WHEN (j->>'stars')::numeric = 1 THEN 1.0 ELSE 0.0 END) / COUNT(*) AS pct_1_star_reviews
    FROM public.review
    GROUP BY j->>'user_id'
)


SELECT 
    -- --- TARGET VARIABLES ---
    r.j->>'review_id' AS review_id,
    (r.j->>'stars')::numeric AS review_stars,
    CASE WHEN (r.j->>'stars')::numeric >= 4 THEN 1 ELSE 0 END AS satisfaction_binary,


    -- --- TEMPORAL & EFFORT VARIABLES ---
    r.j->>'date' AS review_timestamp,
    TO_CHAR((r.j->>'date')::timestamp, 'YYYY-MM-DD') AS join_date_key, 
    EXTRACT(DOW FROM (r.j->>'date')::timestamp) AS day_of_week,
    EXTRACT(HOUR FROM (r.j->>'date')::timestamp) AS hour_of_day,
    CASE WHEN EXTRACT(DOW FROM (r.j->>'date')::timestamp) IN (0, 6) THEN 1 ELSE 0 END AS is_weekend_review,
    
    -- Engagement Metric: Total Character Count of the Review Text
    LENGTH(r.j->>'text') AS review_text_length, 


    -- --- BUSINESS METRICS ---
    b.j->>'business_id' AS business_id,
    b.j->>'name' AS business_name,
    b.j->>'postal_code' AS postal_code,
    (b.j->>'latitude')::numeric AS latitude,
    (b.j->>'longitude')::numeric AS longitude,
    (b.j->>'stars')::numeric AS business_avg_rating,
    (b.j->>'review_count')::int AS business_total_reviews,


    -- --- NEW CATEGORY COLUMNS ---
    CASE WHEN b.j->>'categories' ~* 'Asian|Chinese|Japanese|Sushi|Thai|Vietnamese|Korean|Indian|Ramen|Noodle' THEN 1 ELSE 0 END AS category_asian,
    CASE WHEN b.j->>'categories' ~* 'American|Burger|Steak|Barbeque|BBQ|Wings|Southern|Diner' THEN 1 ELSE 0 END AS category_american,
    CASE WHEN b.j->>'categories' ~* 'Mexican|Taco|Tex-Mex|Burrito' THEN 1 ELSE 0 END AS category_mexican,
    CASE WHEN b.j->>'categories' !~* '(Asian|Chinese|Japanese|Sushi|Thai|Vietnamese|Korean|Indian|Ramen|Noodle|American|Burger|Steak|Barbeque|BBQ|Wings|Southern|Diner|Mexican|Taco|Tex-Mex|Burrito)' THEN 1 ELSE 0 END AS category_others,


    -- --- ROBUST ATTRIBUTE EXTRACTION ---
    CASE WHEN (b.j->'attributes')::text ~* 'WiFi[^,}]*(free|paid)' THEN 1 ELSE 0 END AS has_wifi,
    CASE WHEN (b.j->'attributes')::text ~* 'OutdoorSeating[^,}]*True' THEN 1 ELSE 0 END AS has_outdoor_seating,
    CASE WHEN (b.j->'attributes')::text ~* 'RestaurantsReservations[^,}]*True' THEN 1 ELSE 0 END AS takes_reservations,
    CASE WHEN (b.j->'attributes')::text ~* 'Alcohol[^,}]*(full_bar|beer_and_wine)' THEN 1 ELSE 0 END AS serves_alcohol,
    CAST(SUBSTRING((b.j->'attributes')::text FROM 'RestaurantsPriceRange2[^,}]*(\d)') AS INTEGER) AS price_range,
    CASE WHEN (b.j->'attributes')::text ~* 'GoodForKids[^,}]*True' THEN 1 ELSE 0 END AS good_for_kids,
    CASE WHEN (b.j->'hours')::text ~* '(Saturday|Sunday)' THEN 1 ELSE 0 END AS open_on_weekends,


    -- --- AMBIENCE VIBES ---
    CASE WHEN (b.j->'attributes')::text ~* 'romantic[^,}]*True' THEN 1 ELSE 0 END AS ambience_romantic,
    CASE WHEN (b.j->'attributes')::text ~* 'classy[^,}]*True'   THEN 1 ELSE 0 END AS ambience_classy,
    CASE WHEN (b.j->'attributes')::text ~* 'hipster[^,}]*True'  THEN 1 ELSE 0 END AS ambience_hipster,
    CASE WHEN (b.j->'attributes')::text ~* 'touristy[^,}]*True' THEN 1 ELSE 0 END AS ambience_touristy,
    CASE WHEN (b.j->'attributes')::text ~* 'trendy[^,}]*True'   THEN 1 ELSE 0 END AS ambience_trendy,
    CASE WHEN (b.j->'attributes')::text ~* 'casual[^,}]*True'   THEN 1 ELSE 0 END AS ambience_casual,


    -- --- COMPARATIVE FEATURES ---
    COALESCE(pcs.median_stars_in_zip, 3.5) AS zip_code_median_stars, 
    CASE WHEN (b.j->>'stars')::numeric > COALESCE(pcs.median_stars_in_zip, 3.5) THEN 1 ELSE 0 END AS stars_above_zip_median,
    CASE WHEN zrv.total_zip_reviews > zrv.avg_reviews_across_all_zips THEN 1 ELSE 0 END AS zip_code_above_avg_reviews,


    -- --- DERIVED COUNTS ---
    COALESCE(p.total_photos, 0) AS count_photos_total,
    COALESCE(p.photo_count_food, 0) AS count_photos_food,
    COALESCE(p.photo_count_ambience, 0) AS count_photos_ambience,
    COALESCE(c.historical_checkin_count, 0) AS count_checkins_total,
    
    -- --- USER FEATURES ---
    u.j->>'user_id' AS user_id,
    SPLIT_PART(u.j->>'name', ' ', 1) AS user_first_name,
    (u.j->>'review_count')::int AS user_total_reviews,
    (u.j->>'fans')::int AS user_fan_count,
    
    -- User Critic Consistency
    COALESCE(urs.user_rating_volatility, 0) AS user_rating_volatility,
    
    -- Account Age at time of review
    EXTRACT(EPOCH FROM ((r.j->>'date')::timestamp - (u.j->>'yelping_since')::timestamp)) / 86400 AS user_tenure_days_at_review,


    -- Behavioral / Reaction Ratios
    COALESCE((u.j->>'useful')::numeric, 0) / NULLIF((u.j->>'review_count')::numeric, 0) AS user_useful_ratio,
    COALESCE((u.j->>'funny')::numeric, 0) / NULLIF((u.j->>'review_count')::numeric, 0) AS user_funny_ratio,
    COALESCE((u.j->>'cool')::numeric, 0) / NULLIF((u.j->>'review_count')::numeric, 0) AS user_cool_ratio,
    (COALESCE((u.j->>'useful')::numeric, 0) + COALESCE((u.j->>'funny')::numeric, 0) + COALESCE((u.j->>'cool')::numeric, 0)) / NULLIF((u.j->>'review_count')::numeric, 0) AS user_total_engagement_ratio,


    -- New Historical Propensity Features
    COALESCE(urs.pct_5_star_reviews, 0) AS pct_5_star_reviews,
    COALESCE(urs.pct_1_star_reviews, 0) AS pct_1_star_reviews,
    (u.j->>'average_stars')::numeric - (b.j->>'stars')::numeric AS user_stringency_gap,
    
    CASE WHEN (u.j->>'average_stars')::numeric < 3.5 THEN 1 ELSE 0 END AS persona_tough_critic,
    CASE WHEN (u.j->>'average_stars')::numeric > 4.2 THEN 1 ELSE 0 END AS persona_optimist,


    -- Network Features
    CASE 
        WHEN u.j->>'friends' IS NULL OR u.j->>'friends' = 'None' THEN 0
        ELSE (LENGTH(u.j->>'friends') - LENGTH(REPLACE(u.j->>'friends', ',', '')) + 1)
    END AS user_friend_count,
    CASE 
        WHEN u.j->>'elite' IS NOT NULL AND u.j->>'elite' != '' AND u.j->>'elite' != 'None' THEN 1 
        ELSE 0 
    END AS user_is_elite


FROM public.review r
INNER JOIN public.business b 
    ON r.j->>'business_id' = b.j->>'business_id' 
    AND b.j->>'city' = 'New Orleans' 
    AND b.j->>'categories' LIKE '%Restaurants%'
LEFT JOIN public.users u 
    ON r.j->>'user_id' = u.j->>'user_id'
LEFT JOIN postal_code_stats pcs 
    ON b.j->>'postal_code' = pcs.postal_code
LEFT JOIN zip_review_volume zrv
    ON b.j->>'postal_code' = zrv.postal_code
LEFT JOIN business_photo_stats p 
    ON b.j->>'business_id' = p.business_id
LEFT JOIN checkin_counts c 
    ON b.j->>'business_id' = c.business_id
LEFT JOIN user_rating_stats urs 
    ON r.j->>'user_id' = urs.user_id


WHERE EXTRACT(YEAR FROM (r.j->>'date')::timestamp) = 2018;
